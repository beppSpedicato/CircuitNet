"""Model builder matching drc_prediction/models/build_model.py."""

import models


def build_model(opt):
    opt = dict(opt)
    model_type = opt.pop("model_type")
    model = models.__dict__[model_type](**opt)
    model.init_weights(**opt)
    if opt.get("test_mode", False):
        model.eval()
    return model
