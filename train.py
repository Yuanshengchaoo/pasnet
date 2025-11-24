import os
from global_var import myModelConfig
import tensorflow as tf
from tensorflow.python.client import device_lib
os.environ["CUDA_VISIBLE_DEVICES"] = myModelConfig.availiable_gpus

from keras.utils import multi_gpu_model
from keras import callbacks
from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
import matplotlib.pyplot as plt

plt.switch_backend('agg')


from model import PSENet
from data_generator import pasi_data
from loss_metric import score_loss, siam_loss, locate_loss, score_metric, locate_metric
from self_callbacks import MyEarlyStop
from acc_opt import SGDAccumulate

global patient_dict


# steps_per_epoch_train = int(myModelConfig.num_train_examples_per_epoch // myModelConfig.batch_size)
# steps_per_epoch_val = int(myModelConfig.num_val_examples_per_epoch // myModelConfig.batch_size)
import math
num_train = myModelConfig.num_train_examples_per_epoch
num_val   = myModelConfig.num_val_examples_per_epoch
bs        = myModelConfig.batch_size
steps_per_epoch_train = max(1, int(math.ceil(num_train / float(bs))))
steps_per_epoch_val   = max(1, int(math.ceil(num_val   / float(bs))))
print("steps_per_epoch_train =", steps_per_epoch_train)
print("steps_per_epoch_val   =", steps_per_epoch_val)
print("TF version:", tf.__version__)
print("is_built_with_cuda:", tf.test.is_built_with_cuda())
print("gpu_device_name:", tf.test.gpu_device_name())
print("is_gpu_available:", tf.test.is_gpu_available())
print("local devices:")
for d in device_lib.list_local_devices():
    print("  name:", d.name, " type:", d.device_type)



print("===================判断是否GPU============================")
# 2. 导入 TF + Keras backend
from keras import backend as K
# 3. **这里插入 Session 配置代码**
config = tf.ConfigProto()
config.gpu_options.allow_growth = True       # 按需申请显存，而不是一次性吃满
config.log_device_placement = True           # 打印每个 op 跑在哪个设备上（想安静一点可以先设为 False）
sess = tf.Session(config=config)
K.set_session(sess)                          # 让 Keras 用这个 Session
print("====================判断是否GPU===========================")

# import numpy as np

# def dummy_gen(batch_size):
#     while True:
#         # 两个输入：input_a, input_b，形状和模型输入一致
#         x_a = np.zeros((batch_size, 800, 1024, 3), dtype='float32')
#         x_b = np.zeros((batch_size, 800, 1024, 3), dtype='float32')

#         # 输出字典要和 model.compile 里面的 loss key 对上
#         y = {
#             "scoreA": np.zeros((batch_size, 5), dtype='float32'),
#             "scoreB": np.zeros((batch_size, 5), dtype='float32'),
#             "scoreSiam": np.zeros((batch_size, 5), dtype='float32'),
#             "single_model_1": np.zeros((batch_size, 100, 128, 1), dtype='float32'),
#             "single_model_2": np.zeros((batch_size, 50, 64, 1), dtype='float32'),
#             "single_model_3": np.zeros((batch_size, 25, 32, 1), dtype='float32'),
#             "single_model_4": np.zeros((batch_size, 13, 16, 1), dtype='float32'),
#             "single_model_5": np.zeros((batch_size, 7, 8, 1), dtype='float32'),
#             "single_model_6": np.zeros((batch_size, 100, 128, 1), dtype='float32'),
#             "single_model_7": np.zeros((batch_size, 50, 64, 1), dtype='float32'),
#             "single_model_8": np.zeros((batch_size, 25, 32, 1), dtype='float32'),
#             "single_model_9": np.zeros((batch_size, 13, 16, 1), dtype='float32'),
#             "single_model_10": np.zeros((batch_size, 7, 8, 1), dtype='float32'),
#         }

#         yield [x_a, x_b], y


# # 暂时不用真实的数据生成器
# # data_loader = pasi_data()
# # train_gen = data_loader.train_generator(myModelConfig.batch_size)
# # valid_gen = data_loader.valid_generator(myModelConfig.batch_size)

# train_gen = dummy_gen(myModelConfig.batch_size)
# valid_gen = dummy_gen(myModelConfig.batch_size)

# # 步数也先缩小
# steps_per_epoch_train = 2
# steps_per_epoch_val = 1


print("=============================")
data_loader = pasi_data()
print("==============================")
train_gen = data_loader.train_generator(myModelConfig.batch_size)
valid_gen = data_loader.valid_generator(myModelConfig.batch_size)

siamese_model = PSENet(myModelConfig)

# print(siamese_model.input)
# print(siamese_model.output)
siamese_model.summary()

parallel_model = siamese_model
# parallel_model = multi_gpu_model(siamese_model, gpus=myModelConfig.num_gpus)

sgd_accu = SGDAccumulate(lr=myModelConfig.learning_rate, momentum=myModelConfig.momentum, nesterov=True,
                         accum_iters=myModelConfig.accu_num)
# sgd = optimizers.SGD(lr=learning_rate, momentum=momentum, nesterov=True)

reduce_lr = callbacks.ReduceLROnPlateau(monitor='val_loss', factor=myModelConfig.learning_rate_decay_factor, patience=5,
                                        verbose=1, mode='min', cooldown=10, min_lr=0.00001)
my_early_stop = MyEarlyStop(siamese_model, myModelConfig.checkpoint_dir)
myTensorboard = callbacks.TensorBoard(log_dir=myModelConfig.summary_dir, histogram_freq=0, write_graph=False,
                                      write_images=True)

my_call_back = [my_early_stop, reduce_lr, myTensorboard]
# parallel_model.compile(
#     loss={"scoreA": score_loss, "scoreB": score_loss, "scoreSiam": siam_loss,
#           "single_model_1": locate_loss,
#           "single_model_2": locate_loss,
#           "single_model_3": locate_loss,
#           "single_model_4": locate_loss,
#           "single_model_5": locate_loss,
#           "single_model_6": locate_loss,
#           "single_model_7": locate_loss,
#           "single_model_8": locate_loss,
#           "single_model_9": locate_loss,
#           "single_model_10": locate_loss},
#     loss_weights={"scoreA": 0.1, "scoreB": 0.1, "scoreSiam": 0.05,
#                   "single_model_1": 1,
#                   "single_model_2": 1,
#                   "single_model_3": 1,
#                   "single_model_4": 1,
#                   "single_model_5": 1,
#                   "single_model_6": 1,
#                   "single_model_7": 1,
#                   "single_model_8": 1,
#                   "single_model_9": 1,
#                   "single_model_10": 1},
#     optimizer=sgd_accu,
#     metrics={"scoreA": score_metric, "scoreB": score_metric, "scoreSiam": score_metric,
#              "single_model_1": locate_metric,
#              "single_model_2": locate_metric,
#              "single_model_3": locate_metric,
#              "single_model_4": locate_metric,
#              "single_model_5": locate_metric,
#              "single_model_6": locate_metric,
#              "single_model_7": locate_metric,
#              "single_model_8": locate_metric,
#              "single_model_9": locate_metric,
#              "single_model_10": locate_metric,})

# print("compiled")





loss_list = [
    score_loss,   # output 1: scoreA
    score_loss,   # output 2: scoreB
    siam_loss,    # output 3: scoreSiam
] + [locate_loss] * 10  # output 4-13: 10 个 single_model 输出

loss_weights_list = [
    0.1,  # scoreA
    0.1,  # scoreB
    0.05, # scoreSiam
] + [1.0] * 10

metrics_list = [
    score_metric,   # scoreA
    score_metric,   # scoreB
    score_metric,   # scoreSiam
] + [locate_metric] * 10

parallel_model.compile(
    optimizer=sgd_accu,
    loss=loss_list,
    loss_weights=loss_weights_list,
    metrics=metrics_list
)
print("compiled ok")





print(">>> DEBUG: try to get one batch from train_gen ...")
x_batch, y_batch = next(train_gen)
print(">>> DEBUG: got one batch from train_gen.")

# 看一下形状
if isinstance(x_batch, (list, tuple)):
    for i, xb in enumerate(x_batch):
        print("    x[{}] shape: {}".format(i, getattr(xb, "shape", None)))
else:
    print("    x shape:", getattr(x_batch, "shape", None))

if isinstance(y_batch, dict):
    for k, v in y_batch.items():
        print("    y[{}] shape: {}".format(k, getattr(v, "shape", None)))
else:
    print("    y shape:", getattr(y_batch, "shape", None))

print(">>> DEBUG: one batch ok, now start fit_generator.")



history = None
try:
    history = parallel_model.fit_generator(generator=train_gen, epochs=myModelConfig.num_epochs, verbose=1,
                                           steps_per_epoch=steps_per_epoch_train,
                                           callbacks=my_call_back,
                                           validation_data=valid_gen,
                                           validation_steps=steps_per_epoch_val,
                                           max_queue_size=1,
                                           use_multiprocessing=False,workers=0,
                                           initial_epoch=0)

except KeyboardInterrupt:
    print("Early stop by user !")

except StopIteration:
    print("Training process finished !")

except:
    print("training process error")
    raise


finally:
    if history:
        def plot_train_history(history, train_metrics, val_metrics):
            plt.plot(history.history.get(train_metrics), '-o')
            plt.plot(history.history.get(val_metrics), '-o')
            plt.ylabel(train_metrics)
            plt.xlabel('Epochs')
            plt.legend(['train', 'validation'])


        plt.figure(figsize=(8, 4))
        plt.subplot(2, 2, 1)
        plot_train_history(history, 'loss', 'val_loss')
        plt.subplot(2, 2, 2)
        plot_train_history(history, 'scoreA_score_metric', 'val_scoreA_score_metric')
        plt.subplot(2, 2, 3)
        plot_train_history(history, 'scoreB_score_metric', 'val_scoreB_score_metric')
        plt.subplot(2, 2, 4)
        plot_train_history(history, 'scoreSiam_score_metric', 'val_scoreSiam_score_metric')

        plt.savefig(myModelConfig.history_file)
