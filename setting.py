from yacs.config import CfgNode as CN

_C = CN()

_C.root = "/data/datasets/CLIP"
_C.output_dir = "output"
_C.resume = ""
_C.seed = -1
_C.source_domains = None
_C.target_domains = None
_C.transforms = None
_C.config_file = ""
_C.CFG = "vit_b16_ep5"
_C.dataset_config_file = ""
_C.trainer = ""
_C.backbone = ""
_C.head = ""
_C.eval_only = False
_C.model_dir = ""
_C.load_epoch = 0
_C.no_train = False
_C.log = None
_C.comment = ""
_C.shot = 16

_C.opts = CN()
_C.opts.DATASET = CN(new_allowed=True)
_C.opts.OPTIM = CN(new_allowed=True)
_C.opts.TRAINER = CN(new_allowed=True)
_C.opts.TRAINER.MMADAPTER = CN(new_allowed=True)
_C.opts.DATASET.NUM_SHOTS = 16
_C.opts.DATASET.SUBSAMPLE_CLASSES = 'base'
_C.opts.OPTIM.MAX_EPOCH = 5
_C.opts.TRAINER.MMADAPTER.q = 0.1
_C.opts.TRAINER.MMADAPTER.ADAPTER_DIM = 32
# _C.opts.TRAINER.MMADAPTER.ADAPTER_START = 2