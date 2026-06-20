import os
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from pytorch_lightning.utilities.cli import MODEL_REGISTRY
from bayesian_torch.models.dnn_to_bnn import get_kl_loss

import torchvision.transforms as T
from ..datamodules.camelyon_datamodules import DiscreteRotationTransform
from ..datamodules.datasets.camelyon import Camelyon17

from ..losses import EnsembleLosses
import argparse

from .basemodules import (
    LitTileClassifier,
    EnsembleTileClassifier,
    log_test_metrics,
    log_train_metrics,
    log_val_metrics,
    display_batch,
)
from .models.dropoutResnet import *
from .models.SVIResNet import *
from .models.batchEnsembleResnet import *
from .models.packedEnsembleResnet import *
from .models.maskedEnsembleResnet import *
from .models.batch import RepeatTarget

DEBUG = False


@MODEL_REGISTRY
class MaskedEnsembleResNetClassifier(LitTileClassifier):

    def __init__(
        self,
        size: int,
        num_classes: int,
        lr: float = 1e-4,
        opti_metric: str = "val_loss",
        patience: int = 3,
        num_estimators: int = 4,
        scale: float = 2.0
    ):
        self.num_estimators = num_estimators

        net = masked_resnet(
            in_channels=3,
            num_classes=num_classes,
            arch=size,
            num_estimators=num_estimators,
            scale = scale,
            style = "imagenet"
        )

        super().__init__(net, num_classes, lr=lr)
    # Overwrite predict-loop to perform multiple predictions
    def predict_step(self, batch, batch_idx: int, d_idx: int = 0):
        # v3
        format_batch_fn = RepeatTarget(
                num_repeats=self.num_estimators
            )
            
        _, y_repeated = format_batch_fn(batch)
        #####################
        x, y = batch
        me_out = self.model(x)

        # Reshape: [B * E, C] -> [E, B, C]
        B = x.shape[0]
        E = self.num_estimators 

        me_out_reshape = me_out.view(E, B, -1)
        me_sm = F.softmax(me_out_reshape, dim=-1)

        # [E, B, C] -> [B, C]
        var_sm, mean_sm = torch.var_mean(me_sm, dim=0)
        conf, preds = torch.max(mean_sm, dim=-1)
        # v3
        loss = F.cross_entropy(me_out, y_repeated)
        #####################

        return {"d_idx": d_idx, "softmax": mean_sm, "label": y, "variance": var_sm, "full_probs": me_sm}

    # Overwrite test-loop to perform multiple predictions
    def test_step(self, batch, batch_idx: int, d_idx: int = 0):
        # v3
        format_batch_fn = RepeatTarget(
                num_repeats=self.num_estimators
            )
            
        _, y_repeated = format_batch_fn(batch)
        #####################
        x, y = batch
        me_out = self.model(x)

        # Reshape: [B * E, C] -> [E, B, C]
        B = x.shape[0]
        E = self.num_estimators 

        me_out_reshape = me_out.view(E, B, -1)
        me_sm = F.softmax(me_out_reshape, dim=-1)

        # [E, B, C] -> [B, C]
        var_sm, mean_sm = torch.var_mean(me_sm, dim=0)
        conf, preds = torch.max(mean_sm, dim=-1)
        # v3
        loss = F.cross_entropy(me_out, y_repeated)
        #####################

        log_test_metrics(self, d_idx, preds, y, mean_sm, loss)

        return {"d_idx": d_idx, "softmax": mean_sm, "label": y, "variance": var_sm, "full_probs": me_sm}

    def evaluate(self, batch):
        # v3
        format_batch_fn = RepeatTarget(
                num_repeats=self.num_estimators
            )
            
        x, y = format_batch_fn(batch)

        me_out = self.model(x)

        loss = F.cross_entropy(me_out, y)
        me_sm = F.softmax(me_out, dim=-1)
        conf, preds = torch.max(me_sm, dim=-1)

        return loss, me_sm, preds, y

    def training_step(self, batch, batch_idx: int, d_idx: int = 0):
        loss, out_sm, preds, y = self.evaluate(batch)
        log_train_metrics(self, d_idx, preds, y, loss)
        return {"d_idx": d_idx, "loss": loss}

    def validation_step(self, batch, batch_idx: int, d_idx: int = 0):
        loss, out_sm, preds, y = self.evaluate(batch)
        log_val_metrics(self, d_idx, preds, y, out_sm, loss)
        return {"d_idx": d_idx, "loss": loss}

@MODEL_REGISTRY
class PackedEnsembleResNetClassifier(LitTileClassifier):

    def __init__(
        self,
        size: int,
        num_classes: int,
        lr: float = 1e-4,
        opti_metric: str = "val_loss",
        patience: int = 3,
        num_estimators: int = 4
    ):

        self.num_estimators = num_estimators
        net = packed_resnet(
            in_channels=3,
            num_classes=num_classes,
            arch=size,
            style = "imagenet",
            num_estimators=num_estimators,
            alpha = 2,
            gamma = 2        
        )

        super().__init__(net, num_classes, lr=lr)
    
    # Overwrite test-loop to perform multiple predictions
    def test_step(self, batch, batch_idx: int, d_idx: int = 0):
        # v3
        format_batch_fn = RepeatTarget(
                num_repeats=self.num_estimators
            )
            
        _, y_repeated = format_batch_fn(batch)
        ###########################
        x, y = batch
        pe_out = self.model(x)

        # Reshape: [E * B, C] -> [E, B, C]
        B = x.shape[0]
        E = self.num_estimators 

        pe_out_reshape = pe_out.view(E, B, -1)
        pe_sm = F.softmax(pe_out_reshape, dim=-1)

        # [E, B, C] -> [B, C]
        var_sm, mean_sm = torch.var_mean(pe_sm, dim=0)
        conf, preds = torch.max(mean_sm, dim=-1)

        # v3
        loss = F.cross_entropy(pe_out, y_repeated)
        ###########################

        log_test_metrics(self, d_idx, preds, y, mean_sm, loss)

        return {"d_idx": d_idx, "softmax": mean_sm, "label": y, "variance": var_sm, "full_probs": pe_sm}

    # add it for active learning
    def predict_step(self, batch, batch_idx: int, d_idx: int = 0):
        # v3
        format_batch_fn = RepeatTarget(
                num_repeats=self.num_estimators
            )
            
        _, y_repeated = format_batch_fn(batch)
        ###########################
        x, y = batch
        pe_out = self.model(x)

        # Reshape: [E * B, C] -> [E, B, C]
        B = x.shape[0]
        E = self.num_estimators 

        pe_out_reshape = pe_out.view(E, B, -1)
        pe_sm = F.softmax(pe_out_reshape, dim=-1)

        # [E, B, C] -> [B, C]
        var_sm, mean_sm = torch.var_mean(pe_sm, dim=0)
        conf, preds = torch.max(mean_sm, dim=-1)

        return {"d_idx": d_idx, "softmax": mean_sm, "label": y, "variance": var_sm, "full_probs": pe_sm}

    def evaluate(self, batch):
        # v3
        format_batch_fn = RepeatTarget(
                num_repeats=self.num_estimators
            )
            
        x, y = format_batch_fn(batch)

        pe_out = self.model(x)

        loss = F.cross_entropy(pe_out, y)
        pe_sm = F.softmax(pe_out, dim=-1)
        conf, preds = torch.max(pe_sm, dim=-1)

        return loss, pe_sm, preds, y



    def training_step(self, batch, batch_idx: int, d_idx: int = 0):
        loss, out_sm, preds, y = self.evaluate(batch)
        log_train_metrics(self, d_idx, preds, y, loss)
        return {"d_idx": d_idx, "loss": loss}

    def validation_step(self, batch, batch_idx: int, d_idx: int = 0):
        loss, out_sm, preds, y = self.evaluate(batch)
        log_val_metrics(self, d_idx, preds, y, out_sm, loss)
        return {"d_idx": d_idx, "loss": loss}


@MODEL_REGISTRY
class BatchEnsembleResNetClassifier(LitTileClassifier):

    def __init__(
        self,
        size: int,
        num_classes: int,
        lr: float = 1e-4,
        opti_metric: str = "val_loss",
        patience: int = 3,
        num_estimators: int = 4
    ):
        self.num_estimators = num_estimators
        net = batched_resnet(
            in_channels=3,
            num_classes=num_classes,
            arch=size,
            num_estimators=num_estimators,
            conv_bias = True,
            dropout_rate = 0,
            width_multiplier = 1.0,
            groups=1,
            style = "imagenet"
        )

        super().__init__(net, num_classes, lr=lr)
    # Overwrite predict-loop to perform multiple predictions
    def predict_step(self, batch, batch_idx: int, d_idx: int = 0):
        # v3
        format_batch_fn = RepeatTarget(
                num_repeats=self.num_estimators
            )
            
        _, y_repeated = format_batch_fn(batch)
        ##############

        x, y = batch
        be_out = self.model(x)

        # Reshape: [B * E, C] -> [E, B, C]
        B = x.shape[0]
        E = self.num_estimators 

        be_out_reshape = be_out.view(E, B, -1)
 
        # v4
        be_sm = F.softmax(be_out_reshape, dim=-1)
        # [E, B, C] -> [B, C]
        var_sm, mean_sm = torch.var_mean(be_sm, dim=0)
        conf, preds = torch.max(mean_sm, dim=-1)
        # v3
        loss = F.cross_entropy(be_out, y_repeated)
        ##############

        return {"d_idx": d_idx, "softmax": mean_sm, "label": y, "variance": var_sm, "full_probs": be_sm}

    # Overwrite test-loop to perform multiple predictions
    def test_step(self, batch, batch_idx: int, d_idx: int = 0):
        # v3
        format_batch_fn = RepeatTarget(
                num_repeats=self.num_estimators
            )
            
        _, y_repeated = format_batch_fn(batch)
        ##############

        x, y = batch
        be_out = self.model(x)

        # Reshape: [B * E, C] -> [E, B, C]
        B = x.shape[0]
        E = self.num_estimators 

        be_out_reshape = be_out.view(E, B, -1)
        # be_sm = F.softmax(be_out_reshape, dim=-2)
        # v4
        be_sm = F.softmax(be_out_reshape, dim=-1)
        # [E, B, C] -> [B, C]
        var_sm, mean_sm = torch.var_mean(be_sm, dim=0)
        conf, preds = torch.max(mean_sm, dim=-1)
        # v3
        loss = F.cross_entropy(be_out, y_repeated)
        ##############
        # loss = F.cross_entropy(be_out, y.repeat_interleave(self.num_estimators))

        log_test_metrics(self, d_idx, preds, y, mean_sm, loss)

        return {"d_idx": d_idx, "softmax": mean_sm, "label": y, "variance": var_sm, "full_probs": be_sm}

    def evaluate(self, batch):
        # v3
        format_batch_fn = RepeatTarget(
                num_repeats=self.num_estimators
            )
            
        x, y = format_batch_fn(batch)

        be_out = self.model(x)

        loss = F.cross_entropy(be_out, y)
        be_sm = F.softmax(be_out, dim=-1)
        conf, preds = torch.max(be_sm, dim=-1)

        return loss, be_sm, preds, y

    def training_step(self, batch, batch_idx: int, d_idx: int = 0):
        loss, out_sm, preds, y = self.evaluate(batch)
        log_train_metrics(self, d_idx, preds, y, loss)
        return {"d_idx": d_idx, "loss": loss}

    def validation_step(self, batch, batch_idx: int, d_idx: int = 0):
        loss, out_sm, preds, y = self.evaluate(batch)
        log_val_metrics(self, d_idx, preds, y, out_sm, loss)
        return {"d_idx": d_idx, "loss": loss}


@MODEL_REGISTRY
class ResNetClassifier(LitTileClassifier):

    res_map = {
        18: torchvision.models.resnet18,
        34: torchvision.models.resnet34,
        50: torchvision.models.resnet50,
        101: torchvision.models.resnet101,
        152: torchvision.models.resnet152,
    }

    def __init__(
        self,
        size: int,
        num_classes: int,
        lr: float = 1e-4,
        opti_metric: str = "val_loss",
        patience: int = 3,
    ):

        assert size in ResNetClassifier.res_map

        net = ResNetClassifier.res_map[size](num_classes=num_classes)

        super().__init__(net, num_classes, lr=lr)
    
    # Modify by KW    
    def predict_step(self, batch, batch_idx: int, d_idx: int = 0):

        x, y = batch
        out = self.model(x)
        
        sm = F.softmax(out, dim=-1)

        return {"softmax": sm, "label": y}


@MODEL_REGISTRY
class MCDOResNetClassifier(LitTileClassifier):

    res_map = {
        18: mcdo_resnet18,
        34: mcdo_resnet34,
        50: mcdo_resnet50,
        101: mcdo_resnet101,
        152: mcdo_resnet152,
    }

    def __init__(
        self,
        size: int,
        num_classes: int,
        mc_iterations: int = 20,
        dropout: float = 0.4,
        lr: float = 1e-4,
        opti_metric: str = "val_loss",
        patience: int = 3,
    ):

        assert size in MCDOResNetClassifier.res_map

        net = MCDOResNetClassifier.res_map[size](num_classes, dropout)
        super().__init__(net, num_classes, lr=lr)
        self.mc_iterations = mc_iterations

    # Overwrite test-loop to perform multiple predictions
    def test_step(self, batch, batch_idx: int, d_idx: int = 0):
        # Enable Monte Carlo Dropout
        self.model.dropout.train()
        x, y = batch
        mc_out = torch.vstack([self.model(x).unsqueeze(0) for _ in range(self.mc_iterations)])
        # mc_out has shape (mc_iterations, batch_size, num_classes)
        mc_sm = F.softmax(mc_out, dim=2)
        var_sm, mean_sm = torch.var_mean(mc_sm, dim=0)
        conf, preds = torch.max(mean_sm, dim=1)

        loss = F.cross_entropy(mc_out.mean(dim=0), y)
        log_test_metrics(self, d_idx, preds, y, mean_sm, loss)
        # Modify by KW
        return {"d_idx": d_idx, "softmax": mean_sm, "label": y,  "variance": var_sm, "full_probs": mc_sm}
        # return {"d_idx": d_idx, "softmax": mean_sm, "label": y, "variance": var_sm}

    # Overwrite test-loop to perform multiple predictions
    def predict_step(self, batch, batch_idx: int, d_idx: int = 0):
        # Enable Monte Carlo Dropout
        self.model.dropout.train()
        x, y = batch
        mc_out = torch.vstack([self.model(x).unsqueeze(0) for _ in range(self.mc_iterations)])
        # mc_out has shape (mc_iterations, batch_size, num_classes)
        mc_sm = F.softmax(mc_out, dim=2)
        var_sm, mean_sm = torch.var_mean(mc_sm, dim=0)
        # Modify by KW
        return {"softmax": mean_sm, "label": y,  "variance": var_sm, "full_probs": mc_sm}
        # return {"softmax": mean_sm, "label": y, "variance": var_sm}


@MODEL_REGISTRY
class SVIResNetClassifier(LitTileClassifier):

    res_map = {
        18: svi_resnet18,
        34: svi_resnet34,
        50: svi_resnet50,
        101: svi_resnet101,
        152: svi_resnet152,
    }

    def __init__(
        self,
        size: int,
        num_classes: int,
        svi_samples: int = 20,
        lr: float = 1e-4,
        opti_metric: str = "val_loss",
        patience: int = 3,
        inference: str = "ffg",
        kl_weight: float = 1.0,
        svi_train_samples: int = 1,
        svi_val_samples: int = 1,
    ):

        assert size in SVIResNetClassifier.res_map

        net = SVIResNetClassifier.res_map[size](num_classes, inference)
        super().__init__(net, num_classes, lr=lr)
        self.kl_weight = kl_weight
        self.svi_samples = svi_samples
        self.svi_train_samples = svi_train_samples
        self.svi_val_samples = svi_val_samples

    # Overwrite test-loop to perform multiple predictions
    def test_step(self, batch, batch_idx: int, d_idx: int = 0):
        x, y = batch
        svi_out = torch.vstack([self.model(x).unsqueeze(0) for _ in range(self.svi_samples)])
        # mc_out has shape (mc_iterations, batch_size, num_classes)
        svi_sm = F.softmax(svi_out, dim=2)
        var_sm, mean_sm = torch.var_mean(svi_sm, dim=0)
        conf, preds = torch.max(mean_sm, dim=1)

        loss = F.cross_entropy(svi_out.mean(dim=0), y)
        kl = sum(m.kl_divergence() for m in self.model.modules() if hasattr(m, "kl_divergence"))
        loss += self.kl_weight * kl

        log_test_metrics(self, d_idx, preds, y, mean_sm, loss)
        # Modify by KW
        return {"d_idx": d_idx, "softmax": mean_sm, "label": y, "variance": var_sm, "full_probs": svi_sm}
        # return {"d_idx": d_idx, "softmax": mean_sm, "label": y, "variance": var_sm}

    def evaluate(self, batch, num_iters: int = 1):

        x, y = batch

        list_out = [self.model(x) for _ in range(num_iters)]

        loss = 0.0
        for out in list_out:
            loss += F.cross_entropy(out, y) / num_iters

        if self.kl_weight != 0.0:
            kl = get_kl_loss(self.model)
            loss = loss + kl / x.size(0)

        out = torch.stack(list_out, dim=0).mean(dim=0)
        out_sm = F.softmax(out, dim=1)

        conf, preds = torch.max(out_sm, dim=1)

        return loss, out_sm, preds, y

    def training_step(self, batch, batch_idx: int, d_idx: int = 0):
        loss, out_sm, preds, y = self.evaluate(batch, self.svi_train_samples)
        log_train_metrics(self, d_idx, preds, y, loss)
        return {"d_idx": d_idx, "loss": loss}

    def validation_step(self, batch, batch_idx: int, d_idx: int = 0):
        loss, out_sm, preds, y = self.evaluate(batch, self.svi_val_samples)
        log_val_metrics(self, d_idx, preds, y, out_sm, loss)
        return {"d_idx": d_idx, "loss": loss}

