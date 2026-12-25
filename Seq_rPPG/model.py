"""Seq-rPPG (M_1) model and its spectral transform layer.

Source: https://github.com/KegangWangCCNU/PhysBench_Archived (models.py)
Paper: Kegang Wang et al., "Camera-Based HRV Prediction for Remote Learning
       Environments", arXiv:2305.04161.
License: Responsible AI Source Code License v1.1 (see LICENSE in this folder).

This file is a trimmed copy of the upstream models.py: only the Seq-rPPG
network (M_1 and SpectralTransform) is kept. The network definition is
unchanged; method names and layer names match the released m1.h5 weights.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


class SpectralTransform(layers.Layer):

    def __init__(self, c, size=3):
        super().__init__()
        self.conv1 = keras.Sequential([
            layers.Conv1D(c*2, size, 1, padding='same'),
            layers.BatchNormalization(),
            layers.Activation('relu'),
        ])

    def call(self, y):
        x = tf.transpose(y, (0, 2, 1))
        x = tf.signal.rfft(x)
        r, i = tf.math.real(x), tf.math.imag(x)
        x = tf.concat([r, i], axis=-2)
        x = tf.transpose(x, (0, 2, 1))
        x = self.conv1(x)
        x = tf.transpose(x, (0, 2, 1))
        r, i = tf.split(x, 2, axis=-2)
        x = tf.complex(r, i)
        x = tf.signal.irfft(x)
        x = tf.transpose(x, (0, 2, 1))
        return layers.add([x, y])


class M_1(keras.Model):

    def __init__(self):
        super().__init__()
        self.a = keras.Sequential([
            layers.Reshape((1350, -1)),
            layers.Conv1D(64, 3, 3),
        ])
        self.ST1 = SpectralTransform(64, 5)
        self.conv1_1 = layers.Conv1D(64, 10, 1, padding='same')
        self.atv1 = keras.Sequential([layers.BatchNormalization(), layers.Activation('relu')])
        self.ST2 = SpectralTransform(64, 3)
        self.conv2 = layers.Conv1D(32, 5, 1, padding='same')
        self.atv2 = keras.Sequential([layers.BatchNormalization(), layers.Activation('relu')])
        self.z = keras.Sequential([
            layers.Conv1D(1, 1, 1),
            layers.Reshape((-1,)),
        ])
        self.w = {}

    def call(self, x):
        x = (x - tf.reshape(tf.reduce_mean(x, axis=(1, 2, 3)), (-1, 1, 1, 1, 3))) / tf.reshape(
            tf.math.reduce_std(x, axis=(1, 2, 3)), (-1, 1, 1, 1, 3))
        x = tf.transpose(x, (0, 1, 4, 2, 3))
        x = self.a(x)
        x = self.ST1(x)
        x = self.conv1_1(x)
        x = self.atv1(x)
        x = self.ST2(x)
        x = self.conv2(x)
        x = self.atv2(x)
        return self.z(x)

    def cross(self):
        if 'bn' not in self.w:
            self.w['bn'] = self.atv1, self.atv2
            self._ = keras.Sequential([layers.BatchNormalization(), layers.Activation('relu')]), keras.Sequential([
                layers.BatchNormalization(), layers.Activation('relu')])
            self._[0].build(input_shape=(None, None, 64))
            self._[1].build(input_shape=(None, None, 32))
            self._[0].set_weights(self.atv1.get_weights())
            self._[1].set_weights(self.atv2.get_weights())
            self.atv1, self.atv2 = lambda x: self._[0](x, training=True), lambda x: self._[1](x, training=True)

    def intra(self):
        if 'bn' in self.w:
            self.atv1, self.atv2 = self.w['bn']
            self.w.clear()
