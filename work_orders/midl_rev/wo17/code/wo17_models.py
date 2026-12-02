"""WO-17: single-path encoder with a linear bottleneck. backbone -> Linear(d, K) -> BatchNorm1d(K) = z (the scoring space);
classifier Linear(K, 8) and the GRL domain-head bank both read z. No context encoder, no orthogonality penalty.
Subclass of the repo's SingleEncToolboxLit (not edited): only the net is replaced, so the optimiser groups
(backbone + projector + BN at the encoder lr; adversary heads at lr x adv multiplier; classifier at lr x cls multiplier),
the GRL schedule, warm-up, head bank, inner steps and re-init are the repo's code."""
import sys
sys.path.insert(0, "/data2/cmdir/home/toandq/CSG-Skin-paperB/scripts")
import torch.nn as nn
import r5_models as M


class BottleneckNet(M.SingleEncNet):
    def __init__(self, backbone, n_classes, n_domains, head_specs, pretrained=True, k=16):
        super().__init__(backbone, n_classes, n_domains, head_specs, pretrained)
        d = self.feat_dim
        self.k = int(k)
        self.feat_bn = nn.Sequential(nn.Linear(d, self.k), nn.BatchNorm1d(self.k))  # optimiser puts feat_bn in the encoder group
        self.classifier = nn.Linear(self.k, n_classes)
        self.adv = M.AdversaryBank(self.k, n_domains, head_specs)


class BottleneckLit(M.SingleEncToolboxLit):
    def __init__(self, bottleneck=16, **kw):
        super().__init__(**kw)
        tb = self.tb
        self.net = BottleneckNet(kw.get("backbone", "resnet50"), kw.get("n_classes", 8), kw.get("n_domains", 2),
                                 [tuple(h) for h in tb["head_specs"]], kw.get("pretrained", True), bottleneck)
        self.bottleneck = int(bottleneck)
