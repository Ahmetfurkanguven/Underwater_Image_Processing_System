"""
Water-Net Inference
===================
Li et al. (2019) — TIP IEEE, An Underwater Image Enhancement Benchmark.

Mimari: 4-branch CNN (raw + white-balance + CLAHE + gamma) → ağırlıklı füzyon.
Checkpoint: weights/waternet/coarse.model-1500 (TF SavedVariables formatı)

Gereksinim : pip install tensorflow  (TF 2.x, compat.v1 aracılığıyla çalışır)

Checkpoint mevcut: weights/waternet/coarse.model-1500.*
TF kurulmadığında bu modül stub olarak çalışır.
"""

import os
import cv2
import numpy as np

_PROJECT_ROOT   = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_CKPT_DIR       = os.path.join(_PROJECT_ROOT, "weights", "waternet")
_CKPT_AVAILABLE = os.path.isfile(os.path.join(_CKPT_DIR, "coarse.model-1500.index"))

# ── Ön-işlem yardımcıları ─────────────────────────────────────────────────────

def _white_balance(bgr: np.ndarray, p: float = 0.5) -> np.ndarray:
    """Basit percentile tabanlı white balance."""
    result = np.zeros_like(bgr, dtype=np.float32)
    for i in range(3):
        ch    = bgr[:, :, i].astype(np.float32)
        low   = np.percentile(ch, p * 100)
        high  = np.percentile(ch, 100 - p * 100)
        result[:, :, i] = np.clip((ch - low) / (high - low + 1e-6), 0, 1)
    return (result * 255).astype(np.uint8)


def _clahe_branch(bgr: np.ndarray) -> np.ndarray:
    gray  = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray  = clahe.apply(gray)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def _gamma_branch(bgr: np.ndarray, gamma: float = 0.7) -> np.ndarray:
    lut   = (np.arange(256) / 255.0) ** gamma * 255
    return cv2.LUT(bgr, lut.astype(np.uint8))


def _to_float(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


# ── TF模型 ─────────────────────────────────────────────────────────────────────

try:
    import tensorflow as tf
    _TF_AVAILABLE = True
except ImportError:
    _TF_AVAILABLE = False


def _build_conv2d(inp, in_dim, out_dim, kh, kw, name):
    """ops.py conv2d — TF2 compat.v1 ile."""
    with tf.compat.v1.variable_scope(name):
        w = tf.compat.v1.get_variable(
            'w', [kh, kw, in_dim, out_dim],
            initializer=tf.compat.v1.truncated_normal_initializer(stddev=0.02))
        b = tf.compat.v1.get_variable(
            'biases', [out_dim],
            initializer=tf.compat.v1.constant_initializer(0.0))
        conv = tf.nn.conv2d(input=inp, filters=w, strides=[1, 1, 1, 1], padding='SAME')
        return tf.reshape(tf.nn.bias_add(conv, b), tf.shape(conv))


def _build_model(images, images_wb, images_ce, images_gc):
    """Water-Net model() — model.py'den birebir alındı."""
    with tf.compat.v1.variable_scope("main_branch"):
        conb0    = tf.concat([images, images_wb, images_ce, images_gc], axis=3)
        c1 = tf.nn.relu(_build_conv2d(conb0,   16, 128, 7, 7, "conv2wb_1"))
        c2 = tf.nn.relu(_build_conv2d(c1,      128,128, 5, 5, "conv2wb_2"))
        c3 = tf.nn.relu(_build_conv2d(c2,      128,128, 3, 3, "conv2wb_3"))
        c4 = tf.nn.relu(_build_conv2d(c3,      128, 64, 1, 1, "conv2wb_4"))
        c5 = tf.nn.relu(_build_conv2d(c4,       64, 64, 7, 7, "conv2wb_5"))
        c6 = tf.nn.relu(_build_conv2d(c5,       64, 64, 5, 5, "conv2wb_6"))
        c7 = tf.nn.relu(_build_conv2d(c6,       64, 64, 3, 3, "conv2wb_7"))
        w_map = tf.nn.sigmoid(_build_conv2d(c7,  64,  3, 3, 3, "conv2wb_77"))

        b0  = tf.concat([images, images_wb],  axis=3)
        b9  = tf.nn.relu(_build_conv2d(b0,    3, 32, 7, 7, "conv2wb_9"))
        b10 = tf.nn.relu(_build_conv2d(b9,   32, 32, 5, 5, "conv2wb_10"))
        wb1 = tf.nn.relu(_build_conv2d(b10,  32,  3, 3, 3, "conv2wb_11"))

        c11  = tf.concat([images, images_ce], axis=3)
        c99  = tf.nn.relu(_build_conv2d(c11,  3, 32, 7, 7, "conv2wb_99"))
        c100 = tf.nn.relu(_build_conv2d(c99, 32, 32, 5, 5, "conv2wb_100"))
        ce1  = tf.nn.relu(_build_conv2d(c100,32,  3, 3, 3, "conv2wb_111"))

        d11   = tf.concat([images, images_gc], axis=3)
        d999  = tf.nn.relu(_build_conv2d(d11,    3, 32, 7, 7, "conv2wb_999"))
        d1000 = tf.nn.relu(_build_conv2d(d999,  32, 32, 5, 5, "conv2wb_1000"))
        gc1   = tf.nn.relu(_build_conv2d(d1000, 32,  3, 3, 3, "conv2wb_1111"))

        w_wb, w_ce, w_gc = tf.split(w_map, 3, axis=3)
        return wb1 * w_wb + ce1 * w_ce + gc1 * w_gc


class WaterNetInference:
    """Water-Net inference wrapper. TF2 compat.v1 session tabanlı."""

    def __init__(self, ckpt_dir: str | None = None):
        if not _TF_AVAILABLE:
            raise RuntimeError(
                "TensorFlow yüklü değil. `pip install tensorflow` çalıştırın.")

        ckpt_dir = ckpt_dir or _CKPT_DIR
        ckpt_path = os.path.join(ckpt_dir, "coarse.model-1500")
        if not os.path.isfile(ckpt_path + ".index"):
            raise FileNotFoundError(
                f"Water-Net checkpoint bulunamadı: {ckpt_path}.index\n"
                f"Checkpoint dizini: {ckpt_dir}"
            )

        tf.compat.v1.disable_eager_execution()
        self.graph = tf.compat.v1.Graph()
        with self.graph.as_default():
            self.ph = {
                "raw": tf.compat.v1.placeholder(tf.float32, [1, None, None, 3], "images"),
                "wb":  tf.compat.v1.placeholder(tf.float32, [1, None, None, 3], "images_wb"),
                "ce":  tf.compat.v1.placeholder(tf.float32, [1, None, None, 3], "images_ce"),
                "gc":  tf.compat.v1.placeholder(tf.float32, [1, None, None, 3], "images_gc"),
            }
            self.pred = _build_model(
                self.ph["raw"], self.ph["wb"], self.ph["ce"], self.ph["gc"])
            saver = tf.compat.v1.train.Saver()
            self.sess = tf.compat.v1.Session(graph=self.graph)
            self.sess.run(tf.compat.v1.global_variables_initializer())
            saver.restore(self.sess, ckpt_path)
        self.ckpt_path = ckpt_path

    def enhance(self, bgr: np.ndarray) -> np.ndarray:
        """BGR uint8 → geliştirilmiş BGR uint8."""
        h, w = bgr.shape[:2]

        raw_f  = _to_float(bgr)[np.newaxis]
        wb_f   = _to_float(_white_balance(bgr))[np.newaxis]
        ce_f   = _to_float(_clahe_branch(bgr))[np.newaxis]
        gc_f   = _to_float(_gamma_branch(bgr))[np.newaxis]

        out = self.sess.run(self.pred, feed_dict={
            self.ph["raw"]: raw_f,
            self.ph["wb"]:  wb_f,
            self.ph["ce"]:  ce_f,
            self.ph["gc"]:  gc_f,
        })

        out_rgb = np.clip(out[0], 0, 1)
        out_bgr = cv2.cvtColor((out_rgb * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        return out_bgr

    def __del__(self):
        try:
            self.sess.close()
        except Exception:
            pass


# Singleton
_instance     = None
_load_error   = None


def get_model() -> WaterNetInference | None:
    global _instance, _load_error
    if _instance is not None:
        return _instance
    if _load_error is not None:
        return None
    try:
        _instance = WaterNetInference()
        return _instance
    except Exception as e:
        _load_error = str(e)
        return None


def get_load_error() -> str | None:
    return _load_error


def reset():
    global _instance, _load_error
    _instance   = None
    _load_error = None


# Dışarıdan kullanım için
WATERNET_AVAILABLE = _TF_AVAILABLE
CKPT_AVAILABLE     = _CKPT_AVAILABLE
