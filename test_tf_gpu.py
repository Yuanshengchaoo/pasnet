import tensorflow as tf
from keras import backend as K

print("TF:", tf.__version__)

config = tf.ConfigProto()
config.gpu_options.allow_growth = True
config.log_device_placement = True
sess = tf.Session(config=config)
K.set_session(sess)

with tf.device('/gpu:0'):
    a = tf.random_uniform([4000, 4000])
    b = tf.random_uniform([4000, 4000])
    c = tf.matmul(a, b)

sess.run(c)  # 看这一行执行时 log 里是 /device:GPU:0 还是 /device:CPU:0

