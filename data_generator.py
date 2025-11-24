import numpy as np
import os
import re
from PIL import Image, ImageEnhance
import copy

try:
    import openpyxl as _openpyxl
except Exception:
    _openpyxl = None

from global_var import myModelConfig

IMG_W = getattr(myModelConfig, "img_width", 256)
IMG_H = getattr(myModelConfig, "img_height", 200)

# 和网络保持一致的步长
STRIDE_LIST = [8, 16, 32, 64, 128]
RF_LIST = [117, 325, 549, 741, 1125]

# 根据当前分辨率动态计算各个特征层的尺寸（向上取整）
MAP_SIZES = [
    ((IMG_H + s - 1) // s, (IMG_W + s - 1) // s)   # (H, W)
    for s in STRIDE_LIST
]


class pasi_data(object):

    def __init__(self):
        """
        初始化：
        - 优先尝试根据 Excel 构建 patient_dict
        - 失败则退化为平铺列表模式（flat-list），只用 txt/csv 里的打分
        """
        self.patient_dict = None
        try:
            if _openpyxl is None:
                raise RuntimeError("openpyxl not available")
            self.patient_dict = self.build_patient_dict()
            print("[pasi_data] patient_dict loaded from Excel, 使用 Excel+box 模式")
        except Exception as e:
            print("[pasi_data] build_patient_dict failed, fallback 到 flat-list 模式:", e)
            self.patient_dict = None
        


    # ----------------- 基础工具函数 -----------------

    def cal_distance(self, x1, x2, y1, y2):
        # 计算在 input image 上两点的距离
        distance = np.sqrt(np.sum(np.square(np.array([x1, y1]) - np.array([x2, y2]))))
        return distance

    def gaussian_kernel(self, x, y, sigma):
        val = np.exp(- (x * x + y * y) / (2 * sigma * sigma))
        return val

    def single_disease_map_label(self, disease_map_size, RF_size, stride, gt_box, thr):
        """
        :param disease_map_size:  单个 disease map 的 size，[height, width]
        :param gt_box: gt_box, [[x1,y1,x2,y2],[x1,y1,x2,y2],.......],shape=[k,4]
        :return: single_disease_map_label
        """
        label_map = np.zeros(shape=disease_map_size)
        row = len(label_map)
        col = len(label_map[0])

        if len(gt_box) == 0:
            return label_map

        # 先将 box 转为中心点，再转换为 feature map 上的对应点,
        # 并记录该中心对应的 gaussian kernel 的 radius，取其 1/3 作为 sigma。
        center_list = []
        for box in gt_box:
            x1, y1, x2, y2 = box
            center_x = int((x1 + x2) / (2 * stride))
            center_y = int((y1 + y2) / (2 * stride))
            radius = self.cal_distance(x1, x2, y1, y2) / (2 * stride)
            center_list.append([center_x, center_y, radius])

        for y in range(row):
            for x in range(col):
                for center_x, center_y, radius in center_list:
                    if self.cal_distance(x, center_x, y, center_y) <= radius:
                        label_map[y][x] += self.gaussian_kernel(
                            abs(x - center_x),
                            abs(y - center_y),
                            (1.0 / 3.0) * radius
                        )

        return label_map

    # def get_disease_map_label(self, gt_box):
    #     # disease_map_size, RF_size, stride, gt_box, thr
    #     disease_map_size = [[100, 128], [50, 64], [25, 32], [13, 16], [7, 8]]
    #     RF_list = [117, 325, 549, 741, 1125]
    #     stride_list = [8, 16, 32, 64, 128]

    #     map_label_list = []
    #     for index in range(5):
    #         map_label = self.single_disease_map_label(
    #             disease_map_size[index],
    #             RF_list[index],
    #             stride_list[index],
    #             gt_box,
    #             0.3
    #         )
    #         map_label = np.reshape(
    #             map_label,
    #             [disease_map_size[index][0], disease_map_size[index][1], 1]
    #         )
    #         map_label_list.append(map_label)

    #     return map_label_list


    def get_disease_map_label(self, gt_box):
        map_label_list = []
        for (h, w), rf, stride in zip(MAP_SIZES, RF_LIST, STRIDE_LIST):
            disease_map_size = [h, w]
            map_label = self.single_disease_map_label(
                disease_map_size,
                rf,
                stride,
                gt_box,
                0.3
            )
            map_label = np.reshape(map_label, [h, w, 1])
            map_label_list.append(map_label)

        return map_label_list


    # ----------------- 图像预处理 -----------------

    def valid_data_preprocessing(self, origin_img, gt_box):
        if len(gt_box) == 0:
            # 如果未检测到 gt_box, 图像不变
            img = origin_img
        else:
            # 如果检测到 box，需要将 box 变形
            img = origin_img
            w = img.size[0]
            h = img.size[1]

            for i in range(len(gt_box)):
                # 将左上右下坐标转化为中心点+wh 坐标, 注意这里的坐标点都是未归一化的
                center_x = (gt_box[i][0] + gt_box[i][2]) / 2 - 1
                center_y = (gt_box[i][1] + gt_box[i][3]) / 2 - 1

                box_w = gt_box[i][2] - gt_box[i][0]
                box_h = gt_box[i][3] - gt_box[i][1]

                gt_box[i] = [center_x, center_y, box_w, box_h]

                gt_box[i][0] /= w
                gt_box[i][1] /= h
                gt_box[i][2] /= w
                gt_box[i][3] /= h

        img = img.resize((IMG_W, IMG_H))
        img = np.array(img)
        img = img / 255.0

        # 将坐标转化为 resize 过后的左上右下坐标
        for i in range(len(gt_box)):
            # gt_box[i][0] *= 1024
            # gt_box[i][1] *= 800
            # gt_box[i][2] *= 1024
            # gt_box[i][3] *= 800
            gt_box[i][0] *= IMG_W
            gt_box[i][1] *= IMG_H
            gt_box[i][2] *= IMG_W
            gt_box[i][3] *= IMG_H

            left_top_x = max(int(gt_box[i][0] - gt_box[i][2] / 2), 0)
            left_top_y = max(int(gt_box[i][1] - gt_box[i][3] / 2), 0)

            # right_down_x = min(int(gt_box[i][0] + gt_box[i][2] / 2), 1024)
            # right_down_y = min(int(gt_box[i][1] + gt_box[i][3] / 2), 800)
            right_down_x = min(int(gt_box[i][0] + gt_box[i][2] / 2), IMG_W)
            right_down_y = min(int(gt_box[i][1] + gt_box[i][3] / 2), IMG_H)

            gt_box[i] = [left_top_x, left_top_y, right_down_x, right_down_y]
            assert right_down_x > left_top_x and right_down_y > left_top_y, gt_box[i]

        return img, gt_box

    def train_data_preprocessing(self, origin_img, gt_box):
        if len(gt_box) == 0:
            # 如果未检测到 gt_box, 按 70%-100% 的范围随机 crop 图像
            ratio1 = np.random.uniform(0, 0.15)
            shape = origin_img.size
            w = shape[0]
            h = shape[1]

            x1 = int(ratio1 * w)
            y1 = int(ratio1 * h)

            ratio2 = np.random.uniform(0, 0.15)
            x2 = int(w - ratio2 * w)
            y2 = int(h - ratio2 * h)

            box = (x1, y1, x2, y2)
            img = origin_img.crop(box)

        else:
            # 按 gt-box 的边界随机 crop 图像，即每次 crop 不会 crop 到 gt-box
            shape = origin_img.size
            w = shape[0]
            h = shape[1]

            x1_list = [elem[0] for elem in gt_box]
            y1_list = [elem[1] for elem in gt_box]
            x2_list = [elem[2] for elem in gt_box]
            y2_list = [elem[3] for elem in gt_box]

            min_x = min(min(x1_list), int(w * 0.15))
            max_x = max(max(x2_list), int(w * 0.85))

            min_y = min(min(y1_list), int(h * 0.15))
            max_y = max(max(y2_list), int(h * 0.85))

            x1 = np.random.uniform(0, min_x)
            x2 = np.random.uniform(max_x, w)

            y1 = np.random.uniform(0, min_y)
            y2 = np.random.uniform(max_y, h)

            box = (x1, y1, x2, y2)
            img = origin_img.crop(box)

            crop_w = img.size[0]
            crop_h = img.size[1]

            for i in range(len(gt_box)):
                gt_box[i][0] -= (x1 - 1)
                gt_box[i][1] -= (y1 - 1)
                gt_box[i][2] -= (x1 - 1)
                gt_box[i][3] -= (y1 - 1)

                # 将左上右下坐标转化为中心点+wh 坐标
                center_x = (gt_box[i][0] + gt_box[i][2]) / 2 - 1
                center_y = (gt_box[i][1] + gt_box[i][3]) / 2 - 1

                box_w = gt_box[i][2] - gt_box[i][0]
                box_h = gt_box[i][3] - gt_box[i][1]

                gt_box[i] = [center_x, center_y, box_w, box_h]

                gt_box[i][0] /= crop_w
                gt_box[i][1] /= crop_h
                gt_box[i][2] /= crop_w
                gt_box[i][3] /= crop_h

        img = img.resize((IMG_W, IMG_H))

        if np.random.uniform(0, 1) > 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            for i in range(len(gt_box)):
                gt_box[i][0] = 1 - gt_box[i][0]

        if np.random.uniform(0, 1) > 0.5:
            img = img.transpose(Image.FLIP_TOP_BOTTOM)
            for i in range(len(gt_box)):
                gt_box[i][1] = 1 - gt_box[i][1]

        if np.random.uniform(0, 1) > 0.5:
            img_enh = ImageEnhance.Brightness(img)
            brightness = np.random.uniform(0.8, 1.2)
            img = img_enh.enhance(brightness)

        if np.random.uniform(0, 1) > 0.5:
            img_enh = ImageEnhance.Color(img)
            brightness = np.random.uniform(0.8, 1.2)
            img = img_enh.enhance(brightness)

        img = np.array(img)
        img = img / 255.0

        # 将坐标转化为 resize 过后的左上右下坐标
        for i in range(len(gt_box)):
            # gt_box[i][0] *= 1024
            # gt_box[i][1] *= 800
            # gt_box[i][2] *= 1024
            # gt_box[i][3] *= 800

            gt_box[i][0] *= IMG_W
            gt_box[i][1] *= IMG_H
            gt_box[i][2] *= IMG_W
            gt_box[i][3] *= IMG_H

            left_top_x = max(int(gt_box[i][0] - gt_box[i][2] / 2), 0)
            left_top_y = max(int(gt_box[i][1] - gt_box[i][3] / 2), 0)

            right_down_x = min(int(gt_box[i][0] + gt_box[i][2] / 2), IMG_W)
            right_down_y = min(int(gt_box[i][1] + gt_box[i][3] / 2), IMG_H)

            gt_box[i] = [left_top_x, left_top_y, right_down_x, right_down_y]
            assert right_down_x > left_top_x and right_down_y > left_top_y, gt_box[i]

        return img, gt_box

    # ----------------- Excel 解析 -----------------

    def build_patient_dict(self):
        if _openpyxl is None:
            raise RuntimeError("openpyxl not available")

        excel_dir = myModelConfig.excel_path
        wb = _openpyxl.load_workbook(excel_dir)
        sheet = wb["Sheet1"]
        patient_dict = dict()
        patient_list = sheet["A"][1:]

        for elem in patient_list:
            if isinstance(elem.value, str):
                patient_dict[elem.value] = dict()

        part_dict = {"D": "头颈部", "I": "躯干部", "N": "上肢", "S": "下肢", "X": "PASI"}

        # 构建 patient_dict
        for part_index in part_dict.keys():

            # 非 pasi 总分
            if part_index != "X":

                part_name = part_dict[part_index]
                part_area_index = chr(ord(part_index) + 1)
                part_ery_index = chr(ord(part_index) + 2)
                part_sca_index = chr(ord(part_index) + 3)
                part_ind_index = chr(ord(part_index) + 4)

                part_area = sheet[part_area_index][1:]
                part_ery = sheet[part_ery_index][1:]
                part_sca = sheet[part_sca_index][1:]
                part_ind = sheet[part_ind_index][1:]

                # 将不同病人的不同分值加入到对应 dict 里
                for index, area in enumerate(part_area):

                    patient_name = patient_list[index].value
                    cur_area = part_area[index].value
                    cur_ery = part_ery[index].value
                    cur_sca = part_sca[index].value
                    cur_ind = part_ind[index].value

                    # 如果面积为 0，那么其他几个分值一定为 0，直接不处理
                    try:
                        if isinstance(cur_area, (int, float)):
                            cur_area = float(cur_area)
                        elif isinstance(cur_area, str):
                            cur_area = float(cur_area.strip())

                        if cur_area != 0:
                            patient_dict[patient_name][part_name] = dict()
                            patient_dict[patient_name][part_name]["area"] = float(cur_area) / 10.0
                            patient_dict[patient_name][part_name]["erythema"] = float(cur_ery)
                            patient_dict[patient_name][part_name]["scale"] = float(cur_sca)
                            patient_dict[patient_name][part_name]["induration"] = float(cur_ind)

                    except Exception:
                        continue

            else:
                # 当前 part 是 pasi 总分
                part_pasi = sheet["X"][1:]

                for index, pasi in enumerate(part_pasi):
                    patient_name = patient_list[index].value
                    try:
                        patient_dict[patient_name]["pasi"] = float(part_pasi[index].value)
                    except Exception:
                        continue

        return patient_dict

    # ----------------- flat-list 辅助 -----------------

    def _read_flat_list(self, list_file, root_dir):
        """
        读取平铺格式：每行 "filename.jpg,a,b,c,d"
        返回:
            names: 绝对路径列表
            scores: [a, ery, sca, ind, pasi] 列表
        """
        names = []
        scores = []
        with open(list_file, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(',')
                if len(parts) < 5:
                    # 行格式非法
                    continue
                filename = parts[0]
                filename = os.path.basename(filename)
                try:
                    a = float(parts[1])
                    ery = float(parts[2])
                    sca = float(parts[3])
                    ind = float(parts[4])
                except Exception:
                    # 解析失败则跳过
                    continue
                pasi = a + ery + sca + ind
                names.append(os.path.join(root_dir, filename))
                scores.append([a, ery, sca, ind, pasi])
        return names, scores

    def _pair_epoch(self, names, scores):
        idx = np.arange(len(names))
        np.random.shuffle(idx)
        # 确保偶数配对
        if len(idx) % 2 == 1:
            idx = idx[:-1]
        a_idx = idx[0::2]
        b_idx = idx[1::2]
        pairs = list(zip(a_idx, b_idx))
        np.random.shuffle(pairs)
        return pairs

    # ----------------- 训练 generator -----------------

    def train_generator(self, batch_size=1):

        root_dir = myModelConfig.data_root
        train_file = myModelConfig.train_txt_file

        # 平铺模式：当 patient_dict 不可用时，直接按列表文件读取
        if self.patient_dict is None:
            names, scores = self._read_flat_list(train_file, root_dir)
            print("[train_generator-flat] 读取到有效样本数:", len(names))

            if len(names) < 2:
                raise RuntimeError(
                    "flat train_generator: 有效样本数 < 2，无法配对，请检查 {} 是否格式正确".format(train_file)
                )

            while True:
                produced = False  # 本轮是否产生过 batch

                pairs = self._pair_epoch(names, scores)

                batch_img_a, batch_img_b = [], []
                batch_scoreA, batch_scoreB, batch_scoreSiam = [], [], []
                z3 = []; z4 = []; z5 = []; z6 = []; z7 = []
                z3b = []; z4b = []; z5b = []; z6b = []; z7b = []

                for i, j in pairs:
                    try:
                        _img1 = Image.open(names[i])
                        _img2 = Image.open(names[j])
                    except Exception:
                        continue

                    # 无框，走 valid_data_preprocessing 的无框分支
                    img1, _ = self.valid_data_preprocessing(_img1, [])
                    img2, _ = self.valid_data_preprocessing(_img2, [])

                    s1 = scores[i]
                    s2 = scores[j]
                    siam = [abs(e1 - e2) for (e1, e2) in zip(s1, s2)]

                    batch_img_a.append(np.array(img1))
                    batch_img_b.append(np.array(img2))
                    batch_scoreA.append(s1)
                    batch_scoreB.append(s2)
                    batch_scoreSiam.append(siam)

                    # if len(z3) < len(batch_img_a):
                    #     z3.append(np.zeros((100, 128, 1), dtype=float))
                    #     z4.append(np.zeros((50, 64, 1), dtype=float))
                    #     z5.append(np.zeros((25, 32, 1), dtype=float))
                    #     z6.append(np.zeros((13, 16, 1), dtype=float))
                    #     z7.append(np.zeros((7, 8, 1), dtype=float))
                    #     z3b.append(np.zeros((100, 128, 1), dtype=float))
                    #     z4b.append(np.zeros((50, 64, 1), dtype=float))
                    #     z5b.append(np.zeros((25, 32, 1), dtype=float))
                    #     z6b.append(np.zeros((13, 16, 1), dtype=float))
                    #     z7b.append(np.zeros((7, 8, 1), dtype=float))



                    if len(z3) < len(batch_img_a):
                        (h3, w3), (h4, w4), (h5, w5), (h6, w6), (h7, w7) = MAP_SIZES

                        z3.append(np.zeros((h3, w3, 1), dtype=float))
                        z4.append(np.zeros((h4, w4, 1), dtype=float))
                        z5.append(np.zeros((h5, w5, 1), dtype=float))
                        z6.append(np.zeros((h6, w6, 1), dtype=float))
                        z7.append(np.zeros((h7, w7, 1), dtype=float))

                        z3b.append(np.zeros((h3, w3, 1), dtype=float))
                        z4b.append(np.zeros((h4, w4, 1), dtype=float))
                        z5b.append(np.zeros((h5, w5, 1), dtype=float))
                        z6b.append(np.zeros((h6, w6, 1), dtype=float))
                        z7b.append(np.zeros((h7, w7, 1), dtype=float))


                    if len(batch_img_a) == batch_size:
                        produced = True
                        yield [np.array(batch_img_a), np.array(batch_img_b)], [
                            np.array(batch_scoreA),
                            np.array(batch_scoreB),
                            np.array(batch_scoreSiam),
                            np.array(z3), np.array(z4), np.array(z5), np.array(z6), np.array(z7),
                            np.array(z3b), np.array(z4b), np.array(z5b), np.array(z6b), np.array(z7b)
                        ]
                        batch_img_a, batch_img_b = [], []
                        batch_scoreA, batch_scoreB, batch_scoreSiam = [], [], []
                        z3, z4, z5, z6, z7 = [], [], [], [], []
                        z3b, z4b, z5b, z6b, z7b = [], [], [], [], []

                # 尾批
                if len(batch_img_a) > 0:
                    produced = True
                    yield [np.array(batch_img_a), np.array(batch_img_b)], [
                        np.array(batch_scoreA),
                        np.array(batch_scoreB),
                        np.array(batch_scoreSiam),
                        np.array(z3), np.array(z4), np.array(z5), np.array(z6), np.array(z7),
                        np.array(z3b), np.array(z4b), np.array(z5b), np.array(z6b), np.array(z7b)
                    ]

                if not produced:
                    # 一整轮遍历下来，一个 batch 都没产生，说明所有样本都被跳过了
                    raise RuntimeError(
                        "flat train_generator: 遍历一轮数据后未产生任何 batch，"
                        "请检查 {} 中的行格式是否都被 _read_flat_list 过滤掉了".format(train_file)
                    )
            # 理论上不会走到这里

        # ----------------- 原有 Excel+box 模式 -----------------

        root_dir = myModelConfig.data_root
        train_file = myModelConfig.train_txt_file

        # 读取病人目录列表并展开图片/标注路径
        patient_list = []
        with open(train_file, 'r', encoding='utf-8') as f:
            for line in f.readlines():
                line = line.strip()
                if line:
                    patient_list.append(line)
        patient_list = [elem for elem in patient_list if os.path.isdir(os.path.join(root_dir, elem))]
        print("[train_generator-excel] patient 目录数:", len(patient_list))

        img_list = []
        txt_list = []
        for elem in patient_list:
            patient_path = os.path.join(root_dir, elem)
            _cur_file_list = os.listdir(patient_path)
            _cur_img_list = [
                file for file in _cur_file_list
                if os.path.splitext(file)[-1].lower() == '.jpg'
            ]
            _cur_txt_list = [file[:-3] + 'txt' for file in _cur_img_list]

            cur_img_list = [os.path.join(patient_path, file) for file in _cur_img_list]
            cur_txt_list = [os.path.join(patient_path, file) for file in _cur_txt_list]

            img_list.extend(cur_img_list)
            txt_list.extend(cur_txt_list)

        # 将 txt 标签中的 box 解析为坐标值
        box_list = []
        for elem in txt_list:
            cur_box = []
            with open(elem, 'r') as f:
                for line in f.readlines():
                    box = line.strip().split(',')
                    box = [int(cord) for cord in box]
                    assert len(box) == 4, "failed at %s" % elem
                    assert box[2] > box[0] and box[3] > box[1], elem
                    cur_box.append(box)
            box_list.append(cur_box)

        zip_list = list(zip(img_list, box_list))

        while True:

            produced = False  # 本 epoch 是否产生过 batch

            zip_copy = copy.deepcopy(zip_list)
            np.random.shuffle(zip_copy)

            img_list_epoch = [elem[0] for elem in zip_copy]
            box_list_epoch = [elem[1] for elem in zip_copy]

            batch_img_a = []
            batch_img_b = []

            batch_scoreA = []
            batch_scoreB = []
            batch_scoreSiam = []

            batch_locate_map_p3_a = []
            batch_locate_map_p4_a = []
            batch_locate_map_p5_a = []
            batch_locate_map_p6_a = []
            batch_locate_map_p7_a = []

            batch_locate_map_p3_b = []
            batch_locate_map_p4_b = []
            batch_locate_map_p5_b = []
            batch_locate_map_p6_b = []
            batch_locate_map_p7_b = []

            while len(img_list_epoch) != 0:

                if len(img_list_epoch) >= 2:

                    box1 = box_list_epoch.pop()
                    img1 = img_list_epoch.pop()
                    img1_basename = os.path.basename(img1)
                    name1 = img1_basename[:-4]

                    try:
                        patient_name1, part_name1 = tuple(
                            re.split('-|-|/| |\n|\t', name1)
                        )
                    except Exception:
                        print("parse error for patient name {}".format(name1))
                        continue

                    if patient_name1 not in self.patient_dict.keys():
                        print("patient {} not in patient dict".format(patient_name1))
                        continue
                    if part_name1 not in self.patient_dict[patient_name1].keys():
                        print("part {} not in patient {}'s dict".format(part_name1, patient_name1))
                        continue

                    try:
                        score1_area = self.patient_dict[patient_name1][part_name1]["area"]
                    except Exception:
                        print("area not in patient {}'s {} dict".format(patient_name1, part_name1))
                        score1_area = 0.0

                    try:
                        score1_ery = self.patient_dict[patient_name1][part_name1]["erythema"]
                    except Exception:
                        print("ery not in patient {}'s {} dict".format(patient_name1, part_name1))
                        score1_ery = 0.0

                    try:
                        score1_sca = self.patient_dict[patient_name1][part_name1]["scale"]
                    except Exception:
                        print("sca not in patient {}'s {} dict".format(patient_name1, part_name1))
                        score1_sca = 0.0

                    try:
                        score1_ind = self.patient_dict[patient_name1][part_name1]["induration"]
                    except Exception:
                        print("ind not in patient {}'s {} dict".format(patient_name1, part_name1))
                        score1_ind = 0.0

                    try:
                        score1_pasi = self.patient_dict[patient_name1]["pasi"]
                    except Exception:
                        print("pasi not in patient {}'s dict".format(patient_name1))
                        continue

                    score1 = [score1_area, score1_ery, score1_sca, score1_ind, score1_pasi]
                    _img1 = Image.open(img1)

                    img1, box1 = self.train_data_preprocessing(_img1, box1)
                    map_label1 = self.get_disease_map_label(box1)

                    box2 = box_list_epoch.pop()
                    img2 = img_list_epoch.pop()
                    img2_basename = os.path.basename(img2)
                    name2 = img2_basename[:-4]

                    try:
                        patient_name2, part_name2 = tuple(
                            re.split('-|-|/| |\n|\t', name2)
                        )
                    except Exception:
                        print("parse error for patient name {}".format(name2))
                        continue

                    if patient_name2 not in self.patient_dict.keys():
                        print("patient {} not in patient dict".format(patient_name2))
                        continue
                    if part_name2 not in self.patient_dict[patient_name2].keys():
                        print("part {} not in patient {}'s dict".format(part_name2, patient_name2))
                        continue

                    try:
                        score2_area = self.patient_dict[patient_name2][part_name2]["area"]
                    except Exception:
                        print("area not in patient {}'s {} dict".format(patient_name2, part_name2))
                        score2_area = 0.0

                    try:
                        score2_ery = self.patient_dict[patient_name2][part_name2]["erythema"]
                    except Exception:
                        print("ery not in patient {}'s {} dict".format(patient_name2, part_name2))
                        score2_ery = 0.0

                    try:
                        score2_sca = self.patient_dict[patient_name2][part_name2]["scale"]
                    except Exception:
                        print("sca not in patient {}'s {} dict".format(patient_name2, part_name2))
                        score2_sca = 0.0

                    try:
                        score2_ind = self.patient_dict[patient_name2][part_name2]["induration"]
                    except Exception:
                        print("ind not in patient {}'s {} dict".format(patient_name2, part_name2))
                        score2_ind = 0.0

                    try:
                        score2_pasi = self.patient_dict[patient_name2]["pasi"]
                    except Exception:
                        print("pasi not in patient {}'s dict".format(patient_name2))
                        continue

                    score2 = [score2_area, score2_ery, score2_sca, score2_ind, score2_pasi]
                    _img2 = Image.open(img2)

                    img2, box2 = self.train_data_preprocessing(_img2, box2)
                    map_label2 = self.get_disease_map_label(box2)

                    batch_img_a.append(np.array(img1))
                    batch_img_b.append(np.array(img2))

                    batch_scoreA.append(score1)
                    batch_scoreB.append(score2)
                    batch_scoreSiam.append(
                        [abs(elem[0] - elem[1]) for elem in zip(score1, score2)]
                    )

                    batch_locate_map_p3_a.append(map_label1[0])
                    batch_locate_map_p4_a.append(map_label1[1])
                    batch_locate_map_p5_a.append(map_label1[2])
                    batch_locate_map_p6_a.append(map_label1[3])
                    batch_locate_map_p7_a.append(map_label1[4])

                    batch_locate_map_p3_b.append(map_label2[0])
                    batch_locate_map_p4_b.append(map_label2[1])
                    batch_locate_map_p5_b.append(map_label2[2])
                    batch_locate_map_p6_b.append(map_label2[3])
                    batch_locate_map_p7_b.append(map_label2[4])

                    if len(batch_img_a) == batch_size:
                        produced = True
                        yield [np.array(batch_img_a), np.array(batch_img_b)], [
                            np.array(batch_scoreA),
                            np.array(batch_scoreB),
                            np.array(batch_scoreSiam),

                            np.array(batch_locate_map_p3_a),
                            np.array(batch_locate_map_p4_a),
                            np.array(batch_locate_map_p5_a),
                            np.array(batch_locate_map_p6_a),
                            np.array(batch_locate_map_p7_a),

                            np.array(batch_locate_map_p3_b),
                            np.array(batch_locate_map_p4_b),
                            np.array(batch_locate_map_p5_b),
                            np.array(batch_locate_map_p6_b),
                            np.array(batch_locate_map_p7_b)
                        ]

                        batch_img_a.clear()
                        batch_img_b.clear()
                        batch_scoreA.clear()
                        batch_scoreB.clear()
                        batch_scoreSiam.clear()
                        batch_locate_map_p3_a.clear()
                        batch_locate_map_p4_a.clear()
                        batch_locate_map_p5_a.clear()
                        batch_locate_map_p6_a.clear()
                        batch_locate_map_p7_a.clear()
                        batch_locate_map_p3_b.clear()
                        batch_locate_map_p4_b.clear()
                        batch_locate_map_p5_b.clear()
                        batch_locate_map_p6_b.clear()
                        batch_locate_map_p7_b.clear()
                    else:
                        continue
                else:
                    break

            if len(batch_img_a) + len(batch_img_b) > 0:
                produced = True
                yield [np.array(batch_img_a), np.array(batch_img_b)], [
                    np.array(batch_scoreA),
                    np.array(batch_scoreB),
                    np.array(batch_scoreSiam),

                    np.array(batch_locate_map_p3_a),
                    np.array(batch_locate_map_p4_a),
                    np.array(batch_locate_map_p5_a),
                    np.array(batch_locate_map_p6_a),
                    np.array(batch_locate_map_p7_a),

                    np.array(batch_locate_map_p3_b),
                    np.array(batch_locate_map_p4_b),
                    np.array(batch_locate_map_p5_b),
                    np.array(batch_locate_map_p6_b),
                    np.array(batch_locate_map_p7_b)
                ]

            if not produced:
                raise RuntimeError(
                    "train_generator(Excel 模式): 遍历所有病人目录后未产生任何 batch，"
                    "请检查图像文件名与 Excel 中 patient/part 是否匹配，或 train_txt_file 配置是否正确"
                )

    # ----------------- 验证 generator -----------------

    def valid_generator(self, batch_size=1):

        root_dir = myModelConfig.data_root
        val_file = myModelConfig.val_txt_file

        # 平铺模式
        if self.patient_dict is None:
            names, scores = self._read_flat_list(val_file, root_dir)
            print("[valid_generator-flat] 读取到有效样本数:", len(names))

            if len(names) < 2:
                raise RuntimeError(
                    "flat valid_generator: 有效样本数 < 2，无法配对，请检查 {} 是否格式正确".format(val_file)
                )

            while True:
                produced = False

                pairs = self._pair_epoch(names, scores)

                batch_img_a, batch_img_b = [], []
                batch_scoreA, batch_scoreB, batch_scoreSiam = [], [], []
                z3 = []; z4 = []; z5 = []; z6 = []; z7 = []
                z3b = []; z4b = []; z5b = []; z6b = []; z7b = []

                for i, j in pairs:
                    try:
                        _img1 = Image.open(names[i])
                        _img2 = Image.open(names[j])
                    except Exception:
                        continue

                    img1, _ = self.valid_data_preprocessing(_img1, [])
                    img2, _ = self.valid_data_preprocessing(_img2, [])

                    s1 = scores[i]
                    s2 = scores[j]
                    siam = [abs(e1 - e2) for (e1, e2) in zip(s1, s2)]

                    batch_img_a.append(np.array(img1))
                    batch_img_b.append(np.array(img2))
                    batch_scoreA.append(s1)
                    batch_scoreB.append(s2)
                    batch_scoreSiam.append(siam)

                    # if len(z3) < len(batch_img_a):
                    #     z3.append(np.zeros((100, 128, 1), dtype=float))
                    #     z4.append(np.zeros((50, 64, 1), dtype=float))
                    #     z5.append(np.zeros((25, 32, 1), dtype=float))
                    #     z6.append(np.zeros((13, 16, 1), dtype=float))
                    #     z7.append(np.zeros((7, 8, 1), dtype=float))
                    #     z3b.append(np.zeros((100, 128, 1), dtype=float))
                    #     z4b.append(np.zeros((50, 64, 1), dtype=float))
                    #     z5b.append(np.zeros((25, 32, 1), dtype=float))
                    #     z6b.append(np.zeros((13, 16, 1), dtype=float))
                    #     z7b.append(np.zeros((7, 8, 1), dtype=float))


                    if len(z3) < len(batch_img_a):
                        (h3, w3), (h4, w4), (h5, w5), (h6, w6), (h7, w7) = MAP_SIZES

                        z3.append(np.zeros((h3, w3, 1), dtype=float))
                        z4.append(np.zeros((h4, w4, 1), dtype=float))
                        z5.append(np.zeros((h5, w5, 1), dtype=float))
                        z6.append(np.zeros((h6, w6, 1), dtype=float))
                        z7.append(np.zeros((h7, w7, 1), dtype=float))

                        z3b.append(np.zeros((h3, w3, 1), dtype=float))
                        z4b.append(np.zeros((h4, w4, 1), dtype=float))
                        z5b.append(np.zeros((h5, w5, 1), dtype=float))
                        z6b.append(np.zeros((h6, w6, 1), dtype=float))
                        z7b.append(np.zeros((h7, w7, 1), dtype=float))


                    if len(batch_img_a) == batch_size:
                        produced = True
                        yield [np.array(batch_img_a), np.array(batch_img_b)], [
                            np.array(batch_scoreA),
                            np.array(batch_scoreB),
                            np.array(batch_scoreSiam),
                            np.array(z3), np.array(z4), np.array(z5), np.array(z6), np.array(z7),
                            np.array(z3b), np.array(z4b), np.array(z5b), np.array(z6b), np.array(z7b)
                        ]
                        batch_img_a, batch_img_b = [], []
                        batch_scoreA, batch_scoreB, batch_scoreSiam = [], [], []
                        z3, z4, z5, z6, z7 = [], [], [], [], []
                        z3b, z4b, z5b, z6b, z7b = [], [], [], [], []

                if len(batch_img_a) > 0:
                    produced = True
                    yield [np.array(batch_img_a), np.array(batch_img_b)], [
                        np.array(batch_scoreA),
                        np.array(batch_scoreB),
                        np.array(batch_scoreSiam),
                        np.array(z3), np.array(z4), np.array(z5), np.array(z6), np.array(z7),
                        np.array(z3b), np.array(z4b), np.array(z5b), np.array(z6b), np.array(z7b)
                    ]

                if not produced:
                    raise RuntimeError(
                        "flat valid_generator: 遍历一轮数据后未产生任何 batch，"
                        "请检查 {} 中的行格式是否都被 _read_flat_list 过滤掉了".format(val_file)
                    )
            # 不会走到这里

        # 旧模式：先列举图像与 txt
        patient_list = []
        with open(val_file, 'r', encoding='utf-8') as f:
            for line in f.readlines():
                line = line.strip()
                if line:
                    patient_list.append(line)
        patient_list = [elem for elem in patient_list if os.path.isdir(os.path.join(root_dir, elem))]
        print("[valid_generator-excel] patient 目录数:", len(patient_list))

        img_list = []
        txt_list = []
        for elem in patient_list:
            patient_path = os.path.join(root_dir, elem)
            _cur_file_list = os.listdir(patient_path)
            _cur_img_list = [
                file for file in _cur_file_list
                if os.path.splitext(file)[-1].lower() == '.jpg'
            ]
            _cur_txt_list = [file[:-3] + 'txt' for file in _cur_img_list]

            cur_img_list = [os.path.join(patient_path, file) for file in _cur_img_list]
            cur_txt_list = [os.path.join(patient_path, file) for file in _cur_txt_list]

            img_list.extend(cur_img_list)
            txt_list.extend(cur_txt_list)

        # 将 txt 标签中的 box 解析为坐标值
        box_list = []
        for elem in txt_list:
            cur_box = []
            with open(elem, 'r') as f:
                for line in f.readlines():
                    box = line.strip().split(',')
                    box = [int(cord) for cord in box]
                    assert len(box) == 4, "failed at %s" % elem
                    assert box[2] > box[0] and box[3] > box[1], elem
                    cur_box.append(box)
            box_list.append(cur_box)

        zip_list = list(zip(img_list, box_list))

        while True:

            produced = False

            zip_copy = copy.deepcopy(zip_list)
            np.random.shuffle(zip_copy)

            img_list_epoch = [elem[0] for elem in zip_copy]
            box_list_epoch = [elem[1] for elem in zip_copy]

            batch_img_a = []
            batch_img_b = []

            batch_scoreA = []
            batch_scoreB = []
            batch_scoreSiam = []

            batch_locate_map_p3_a = []
            batch_locate_map_p4_a = []
            batch_locate_map_p5_a = []
            batch_locate_map_p6_a = []
            batch_locate_map_p7_a = []

            batch_locate_map_p3_b = []
            batch_locate_map_p4_b = []
            batch_locate_map_p5_b = []
            batch_locate_map_p6_b = []
            batch_locate_map_p7_b = []

            while len(img_list_epoch) != 0:

                if len(img_list_epoch) >= 2:

                    box1 = box_list_epoch.pop()
                    img1 = img_list_epoch.pop()
                    img1_basename = os.path.basename(img1)
                    name1 = img1_basename[:-4]

                    try:
                        patient_name1, part_name1 = tuple(
                            re.split('-|-|/| |\n|\t', name1)
                        )
                    except Exception:
                        print("parse error for patient name {}".format(name1))
                        continue

                    if patient_name1 not in self.patient_dict.keys():
                        print("patient {} not in patient dict".format(patient_name1))
                        continue
                    if part_name1 not in self.patient_dict[patient_name1].keys():
                        print("part {} not in patient {}'s dict".format(part_name1, patient_name1))
                        continue

                    try:
                        score1_area = self.patient_dict[patient_name1][part_name1]["area"]
                    except Exception:
                        print("area not in patient {}'s {} dict".format(patient_name1, part_name1))
                        score1_area = 0.0

                    try:
                        score1_ery = self.patient_dict[patient_name1][part_name1]["erythema"]
                    except Exception:
                        print("ery not in patient {}'s {} dict".format(patient_name1, part_name1))
                        score1_ery = 0.0

                    try:
                        score1_sca = self.patient_dict[patient_name1][part_name1]["scale"]
                    except Exception:
                        print("sca not in patient {}'s {} dict".format(patient_name1, part_name1))
                        score1_sca = 0.0

                    try:
                        score1_ind = self.patient_dict[patient_name1][part_name1]["induration"]
                    except Exception:
                        print("ind not in patient {}'s {} dict".format(patient_name1, part_name1))
                        score1_ind = 0.0

                    try:
                        score1_pasi = self.patient_dict[patient_name1]["pasi"]
                    except Exception:
                        print("pasi not in patient {}'s dict".format(patient_name1))
                        continue

                    score1 = [score1_area, score1_ery, score1_sca, score1_ind, score1_pasi]
                    _img1 = Image.open(img1)
                    img1, box1 = self.valid_data_preprocessing(_img1, box1)
                    map_label1 = self.get_disease_map_label(box1)

                    box2 = box_list_epoch.pop()
                    img2 = img_list_epoch.pop()
                    img2_basename = os.path.basename(img2)
                    name2 = img2_basename[:-4]

                    try:
                        patient_name2, part_name2 = tuple(
                            re.split('-|-|/| |\n|\t', name2)
                        )
                    except Exception:
                        print("parse error for patient name {}".format(name2))
                        continue

                    if patient_name2 not in self.patient_dict.keys():
                        print("patient {} not in patient dict".format(patient_name2))
                        continue
                    if part_name2 not in self.patient_dict[patient_name2].keys():
                        print("part {} not in patient {}'s dict".format(part_name2, patient_name2))
                        continue

                    try:
                        score2_area = self.patient_dict[patient_name2][part_name2]["area"]
                    except Exception:
                        print("area not in patient {}'s {} dict".format(patient_name2, part_name2))
                        score2_area = 0.0

                    try:
                        score2_ery = self.patient_dict[patient_name2][part_name2]["erythema"]
                    except Exception:
                        print("ery not in patient {}'s {} dict".format(patient_name2, part_name2))
                        score2_ery = 0.0

                    try:
                        score2_sca = self.patient_dict[patient_name2][part_name2]["scale"]
                    except Exception:
                        print("sca not in patient {}'s {} dict".format(patient_name2, part_name2))
                        score2_sca = 0.0

                    try:
                        score2_ind = self.patient_dict[patient_name2][part_name2]["induration"]
                    except Exception:
                        print("ind not in patient {}'s {} dict".format(patient_name2, part_name2))
                        score2_ind = 0.0

                    try:
                        score2_pasi = self.patient_dict[patient_name2]["pasi"]
                    except Exception:
                        print("pasi not in patient {}'s dict".format(patient_name2))
                        continue

                    score2 = [score2_area, score2_ery, score2_sca, score2_ind, score2_pasi]
                    _img2 = Image.open(img2)
                    img2, box2 = self.valid_data_preprocessing(_img2, box2)
                    map_label2 = self.get_disease_map_label(box2)

                    batch_img_a.append(np.array(img1))
                    batch_img_b.append(np.array(img2))

                    batch_scoreA.append(score1)
                    batch_scoreB.append(score2)
                    batch_scoreSiam.append(
                        [abs(elem[0] - elem[1]) for elem in zip(score1, score2)]
                    )

                    batch_locate_map_p3_a.append(map_label1[0])
                    batch_locate_map_p4_a.append(map_label1[1])
                    batch_locate_map_p5_a.append(map_label1[2])
                    batch_locate_map_p6_a.append(map_label1[3])
                    batch_locate_map_p7_a.append(map_label1[4])

                    batch_locate_map_p3_b.append(map_label2[0])
                    batch_locate_map_p4_b.append(map_label2[1])
                    batch_locate_map_p5_b.append(map_label2[2])
                    batch_locate_map_p6_b.append(map_label2[3])
                    batch_locate_map_p7_b.append(map_label2[4])

                    if len(batch_img_a) == batch_size:
                        produced = True
                        yield [np.array(batch_img_a), np.array(batch_img_b)], [
                            np.array(batch_scoreA),
                            np.array(batch_scoreB),
                            np.array(batch_scoreSiam),

                            np.array(batch_locate_map_p3_a),
                            np.array(batch_locate_map_p4_a),
                            np.array(batch_locate_map_p5_a),
                            np.array(batch_locate_map_p6_a),
                            np.array(batch_locate_map_p7_a),

                            np.array(batch_locate_map_p3_b),
                            np.array(batch_locate_map_p4_b),
                            np.array(batch_locate_map_p5_b),
                            np.array(batch_locate_map_p6_b),
                            np.array(batch_locate_map_p7_b)
                        ]

                        batch_img_a.clear()
                        batch_img_b.clear()
                        batch_scoreA.clear()
                        batch_scoreB.clear()
                        batch_scoreSiam.clear()
                        batch_locate_map_p3_a.clear()
                        batch_locate_map_p4_a.clear()
                        batch_locate_map_p5_a.clear()
                        batch_locate_map_p6_a.clear()
                        batch_locate_map_p7_a.clear()
                        batch_locate_map_p3_b.clear()
                        batch_locate_map_p4_b.clear()
                        batch_locate_map_p5_b.clear()
                        batch_locate_map_p6_b.clear()
                        batch_locate_map_p7_b.clear()
                    else:
                        continue
                else:
                    break

            if len(batch_img_a) + len(batch_img_b) > 0:
                produced = True
                yield [np.array(batch_img_a), np.array(batch_img_b)], [
                    np.array(batch_scoreA),
                    np.array(batch_scoreB),
                    np.array(batch_scoreSiam),

                    np.array(batch_locate_map_p3_a),
                    np.array(batch_locate_map_p4_a),
                    np.array(batch_locate_map_p5_a),
                    np.array(batch_locate_map_p6_a),
                    np.array(batch_locate_map_p7_a),

                    np.array(batch_locate_map_p3_b),
                    np.array(batch_locate_map_p4_b),
                    np.array(batch_locate_map_p5_b),
                    np.array(batch_locate_map_p6_b),
                    np.array(batch_locate_map_p7_b)
                ]

            if not produced:
                raise RuntimeError(
                    "valid_generator(Excel 模式): 遍历所有病人目录后未产生任何 batch，"
                    "请检查图像文件名与 Excel 中 patient/part 是否匹配，或 val_txt_file 配置是否正确"
                )

    # ----------------- 测试 generator （基本沿用原逻辑） -----------------

    def test_generator(self, batch_size=1):
        root_dir = myModelConfig.data_root
        val_file = myModelConfig.val_txt_file

        # 平铺模式：直接读取文件与分值，无 box
        if self.patient_dict is None:
            names, scores = self._read_flat_list(val_file, root_dir)
            idx = np.arange(len(names))
            np.random.shuffle(idx)
            if len(idx) % 2 == 1:
                idx = idx[:-1]
            a_idx = idx[0::2]
            b_idx = idx[1::2]
            for i, j in zip(a_idx, b_idx):
                try:
                    _img1 = Image.open(names[i])
                    _img2 = Image.open(names[j])
                except Exception:
                    continue
                img1, _ = self.valid_data_preprocessing(_img1, [])
                img2, _ = self.valid_data_preprocessing(_img2, [])
                s1 = scores[i]
                s2 = scores[j]
                siam = [abs(e1 - e2) for (e1, e2) in zip(s1, s2)]
                yield names[i], names[j], [np.array([img1]), np.array([img2])], [
                    np.array([s1]),
                    np.array([s2]),
                    np.array([siam])
                ]

        # 原有目录/box 模式
        patient_list = []
        with open(val_file, 'r', encoding='utf-8') as f:
            for line in f.readlines():
                line = line.strip()
                patient_list.append(line)

        patient_list = [elem for elem in patient_list if os.path.isdir(os.path.join(root_dir, elem))]

        img_list = []
        txt_list = []

        for elem in patient_list:
            patient_path = os.path.join(root_dir, elem)
            _cur_file_list = os.listdir(patient_path)
            _cur_img_list = [
                file for file in _cur_file_list
                if os.path.splitext(file)[-1].lower() == '.jpg'
            ]
            _cur_txt_list = [file[:-3] + 'txt' for file in _cur_img_list]

            cur_img_list = [os.path.join(patient_path, file) for file in _cur_img_list]
            cur_txt_list = [os.path.join(patient_path, file) for file in _cur_txt_list]

            img_list.extend(cur_img_list)
            txt_list.extend(cur_txt_list)

        box_list = []
        for elem in txt_list:
            cur_box = []
            with open(elem, 'r', encoding='utf-8') as f:
                for line in f.readlines():
                    box = line.strip().split(',')
                    box = [int(cord) for cord in box]
                    assert len(box) == 4, "failed at %s" % elem
                    assert box[2] > box[0] and box[3] > box[1], elem
                    cur_box.append(box)
            box_list.append(cur_box)

        zip_list = list(zip(img_list, box_list))

        img_list_epoch = [elem[0] for elem in zip_list]
        box_list_epoch = [elem[1] for elem in zip_list]

        while len(img_list_epoch) != 0:

            if len(img_list_epoch) >= 2:
                box1 = box_list_epoch.pop()
                img1 = img_list_epoch.pop()
                img1_basename = os.path.basename(img1)
                name1 = img1_basename[:-4]

                try:
                    patient_name1, part_name1 = tuple(re.split('-|-|/| |\n|\t', name1))

                except Exception:
                    continue

                if patient_name1 not in self.patient_dict.keys():
                    continue
                if part_name1 not in self.patient_dict[patient_name1].keys():
                    continue

                try:
                    score1_area = self.patient_dict[patient_name1][part_name1]["area"]
                except Exception:
                    score1_area = 0.0

                try:
                    score1_ery = self.patient_dict[patient_name1][part_name1]["erythema"]
                except Exception:
                    score1_ery = 0.0

                try:
                    score1_sca = self.patient_dict[patient_name1][part_name1]["scale"]
                except Exception:
                    score1_sca = 0.0

                try:
                    score1_ind = self.patient_dict[patient_name1][part_name1]["induration"]
                except Exception:
                    score1_ind = 0.0

                try:
                    score1_pasi = self.patient_dict[patient_name1]["pasi"]
                except Exception:
                    continue

                score1 = [score1_area, score1_ery, score1_sca, score1_ind, score1_pasi]
                _img1 = Image.open(img1)
                img1, box1 = self.valid_data_preprocessing(_img1, box1)
                map_label1 = self.get_disease_map_label(box1)

                box2 = box_list_epoch.pop()
                img2 = img_list_epoch.pop()
                img2_basename = os.path.basename(img2)
                name2 = img2_basename[:-4]

                try:
                    patient_name2, part_name2 = tuple(re.split('-|-|/| |\n|\t', name2))
                except Exception:
                    continue

                if patient_name2 not in self.patient_dict.keys():
                    continue
                if part_name2 not in self.patient_dict[patient_name2].keys():
                    continue

                try:
                    score2_area = self.patient_dict[patient_name2][part_name2]["area"] / 10.0
                except Exception:
                    score2_area = 0.0

                try:
                    score2_ery = self.patient_dict[patient_name2][part_name2]["erythema"]
                except Exception:
                    score2_ery = 0.0

                try:
                    score2_sca = self.patient_dict[patient_name2][part_name2]["scale"]
                except Exception:
                    score2_sca = 0.0

                try:
                    score2_ind = self.patient_dict[patient_name2][part_name2]["induration"]
                except Exception:
                    score2_ind = 0.0

                try:
                    score2_pasi = self.patient_dict[patient_name2]["pasi"]
                except Exception:
                    continue

                score2 = [score2_area, score2_ery, score2_sca, score2_ind, score2_pasi]

                _img2 = Image.open(img2)
                img2, box2 = self.valid_data_preprocessing(_img2, box2)
                map_label2 = self.get_disease_map_label(box2)

                yield_img = [np.array([img1]), np.array([img2])]
                yield_label = [[score1], [score2], [[abs(elem[0] - elem[1]) for elem in zip(score1, score2)]]]

                [yield_label.append([elem]) for elem in map_label1]
                [yield_label.append([elem]) for elem in map_label2]

                yield img1_basename, img2_basename, yield_img, yield_label

            else:
                break


def test_generator(batch_size=1):
    # wrapper to keep test.py import stable
    return pasi_data().test_generator(batch_size=batch_size)

