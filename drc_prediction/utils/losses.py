# Copyright 2022 CircuitNet. All rights reserved.

import functools

import torch
import torch.nn as nn
import torch.nn.functional as F

import utils.losses as losses


def build_loss(opt):
    loss_type = opt.pop('loss_type')
    loss_weight = float(opt.get('loss_weight', 100.0))
    if loss_type == 'BiasedMSELoss':
        return losses.__dict__[loss_type](
            s=float(opt.get('biased_loss_s', 1.0)),
            b=float(opt.get('biased_loss_b', 0.0)),
            loss_weight=loss_weight,
            reduction=opt.get('reduction', 'mean'),
            sample_wise=bool(opt.get('sample_wise', False)),
        )
    if loss_type in ('MSELoss', 'L1Loss'):
        return losses.__dict__[loss_type](
            loss_weight=loss_weight,
            reduction=opt.get('reduction', 'mean'),
            sample_wise=bool(opt.get('sample_wise', False)),
        )
    return losses.__dict__[loss_type]()


def compute_per_sample_loss(loss_fn, pred, target):
    """Compute per-sample loss tensor of shape ``[B]`` for episodic meta-learning."""
    loss_weight = float(getattr(loss_fn, 'loss_weight', 1.0))
    if isinstance(loss_fn, BiasedMSELoss):
        sq_err = F.mse_loss(pred, target, reduction='none')
        bias_weight = 1.0 / (1.0 + torch.exp(loss_fn.s * (loss_fn.b - target)))
        weighted = (sq_err * bias_weight).sum(dim=(1, 2, 3))
        denom = bias_weight.sum(dim=(1, 2, 3)) + 1e-12
        return loss_weight * (weighted / denom)
    if isinstance(loss_fn, L1Loss):
        return loss_weight * F.l1_loss(pred, target, reduction='none').mean(dim=(1, 2, 3))
    if isinstance(loss_fn, MSELoss):
        return loss_weight * F.mse_loss(pred, target, reduction='none').mean(dim=(1, 2, 3))
    return F.mse_loss(pred, target, reduction='none').mean(dim=(1, 2, 3))

__all__ = ['L1Loss', 'MSELoss', 'BiasedMSELoss']


def reduce_loss(loss, reduction):
    reduction_enum = F._Reduction.get_enum(reduction)
    if reduction_enum == 0:
        return loss
    if reduction_enum == 1:
        return loss.mean()

    return loss.sum()


def mask_reduce_loss(loss, weight=None, reduction='mean', sample_wise=False):
    if weight is not None:
        assert weight.dim() == loss.dim()
        assert weight.size(1) == 1 or weight.size(1) == loss.size(1)
        loss = loss * weight

    if weight is None or reduction == 'sum':
        loss = reduce_loss(loss, reduction)
    elif reduction == 'mean':
        if weight.size(1) == 1:
            weight = weight.expand_as(loss)
        eps = 1e-12

        if sample_wise:
            weight = weight.sum(dim=[1, 2, 3], keepdim=True)
            loss = (loss / (weight + eps)).sum() / weight.size(0)
        else:
            loss = loss.sum() / (weight.sum() + eps)

    return loss

def masked_loss(loss_func):
    @functools.wraps(loss_func)
    def wrapper(pred,
                target,
                weight=None,
                reduction='mean',
                sample_wise=False,
                **kwargs):
        loss = loss_func(pred, target, **kwargs)
        loss = mask_reduce_loss(loss, weight, reduction, sample_wise)
        return loss

    return wrapper

@masked_loss
def l1_loss(pred, target):
    return F.l1_loss(pred, target, reduction='none')


@masked_loss
def mse_loss(pred, target):
    return F.mse_loss(pred, target, reduction='none')

class L1Loss(nn.Module):
    def __init__(self, loss_weight=100.0, reduction='mean', sample_wise=False):
        super().__init__()

        self.loss_weight = loss_weight
        self.reduction = reduction
        self.sample_wise = sample_wise

    def forward(self, pred, target, weight=None, **kwargs):
        return self.loss_weight * l1_loss(
            pred,
            target,
            weight,
            reduction=self.reduction,
            sample_wise=self.sample_wise
        )



class MSELoss(nn.Module):
    def __init__(self, loss_weight=100.0, reduction='mean', sample_wise=False):
        super().__init__()
        self.loss_weight = loss_weight
        self.reduction = reduction
        self.sample_wise = sample_wise

    def forward(self, pred, target, weight=None, **kwargs):
        return self.loss_weight * mse_loss(
            pred,
            target,
            weight,
            reduction=self.reduction,
            sample_wise=self.sample_wise
        )


class BiasedMSELoss(nn.Module):
    def __init__(self, s=1.0, b=0.0, loss_weight=100.0, reduction='mean', sample_wise=False):
        super().__init__()
        self.s = s
        self.b = b
        self.loss_weight = loss_weight
        self.reduction = reduction
        self.sample_wise = sample_wise

    def forward(self, pred, target, weight=None, **kwargs):
        bias_weight = 1.0 / (1.0 + torch.exp(self.s * (self.b - target)))
        return self.loss_weight * mse_loss(
            pred,
            target,
            weight=bias_weight if weight is None else weight * bias_weight,
            reduction=self.reduction,
            sample_wise=self.sample_wise,
        )