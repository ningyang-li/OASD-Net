# -*- coding: utf-8 -*-
from detectron2.config import CfgNode as CN


def add_oasd_net_config(cfg):
    """
    Add config for OASD-Net.
    """
    # NOTE: configs from original mask2former
    # data config
    # select the dataset mapper
    cfg.INPUT.DATASET_MAPPER_NAME = "OASDNet_semantic"
    # Color augmentation
    cfg.INPUT.COLOR_AUG_SSD = False
    # We retry random cropping until no single category in semantic segmentation GT occupies more
    # than `SINGLE_CATEGORY_MAX_AREA` part of the crop.
    cfg.INPUT.CROP.SINGLE_CATEGORY_MAX_AREA = 1.0
    # Pad image and segmentation GT in dataset mapper.
    cfg.INPUT.SIZE_DIVISIBILITY = -1

    # solver config
    # weight decay on embedding
    cfg.SOLVER.WEIGHT_DECAY_EMBED = 0.0
    # optimizer
    cfg.SOLVER.OPTIMIZER = "ADAMW"
    cfg.SOLVER.BACKBONE_MULTIPLIER = 0.1

    # OASDNet model config
    cfg.MODEL.OASDNET = CN()
    cfg.MODEL.OASDNET.LEARN_TGT = False

    # loss
    cfg.MODEL.OASDNET.PANO_BOX_LOSS = False
    cfg.MODEL.OASDNET.SEMANTIC_CE_LOSS = False
    cfg.MODEL.OASDNET.DEEP_SUPERVISION = True
    cfg.MODEL.OASDNET.NO_OBJECT_WEIGHT = 0.1
    cfg.MODEL.OASDNET.CLASS_WEIGHT = 4.0
    cfg.MODEL.OASDNET.DICE_WEIGHT = 5.0
    cfg.MODEL.OASDNET.MASK_WEIGHT = 5.0
    cfg.MODEL.OASDNET.BOX_WEIGHT = 5.
    cfg.MODEL.OASDNET.GIOU_WEIGHT = 2.

    # cost weight
    cfg.MODEL.OASDNET.COST_CLASS_WEIGHT = 4.0
    cfg.MODEL.OASDNET.COST_DICE_WEIGHT = 5.0
    cfg.MODEL.OASDNET.COST_MASK_WEIGHT = 5.0
    cfg.MODEL.OASDNET.COST_BOX_WEIGHT = 5.
    cfg.MODEL.OASDNET.COST_GIOU_WEIGHT = 2.

    # transformer config
    cfg.MODEL.OASDNET.NHEADS = 8
    cfg.MODEL.OASDNET.DROPOUT = 0.1
    cfg.MODEL.OASDNET.DIM_FEEDFORWARD = 2048
    cfg.MODEL.OASDNET.ENC_LAYERS = 0
    cfg.MODEL.OASDNET.DEC_LAYERS = 6
    cfg.MODEL.OASDNET.INITIAL_PRED = True
    cfg.MODEL.OASDNET.PRE_NORM = False
    cfg.MODEL.OASDNET.BOX_LOSS = True
    cfg.MODEL.OASDNET.HIDDEN_DIM = 256
    cfg.MODEL.OASDNET.NUM_OBJECT_QUERIES = 100

    cfg.MODEL.OASDNET.ENFORCE_INPUT_PROJ = False
    cfg.MODEL.OASDNET.TWO_STAGE = True
    cfg.MODEL.OASDNET.INITIALIZE_BOX_TYPE = 'no'  # ['no', 'bitmask', 'mask2box']
    cfg.MODEL.OASDNET.DN="seg"
    cfg.MODEL.OASDNET.DN_NOISE_SCALE=0.4
    cfg.MODEL.OASDNET.DN_NUM=100
    cfg.MODEL.OASDNET.PRED_CONV=False

    cfg.MODEL.OASDNET.EVAL_FLAG = 1

    # MSDeformAttn encoder configs
    cfg.MODEL.SEM_SEG_HEAD.DEFORMABLE_TRANSFORMER_ENCODER_IN_FEATURES = ["res3", "res4", "res5"]
    cfg.MODEL.SEM_SEG_HEAD.DEFORMABLE_TRANSFORMER_ENCODER_N_POINTS = 4
    cfg.MODEL.SEM_SEG_HEAD.DEFORMABLE_TRANSFORMER_ENCODER_N_HEADS = 8
    cfg.MODEL.SEM_SEG_HEAD.DIM_FEEDFORWARD = 1024
    cfg.MODEL.SEM_SEG_HEAD.NUM_FEATURE_LEVELS = 3
    cfg.MODEL.SEM_SEG_HEAD.TOTAL_NUM_FEATURE_LEVELS = 4
    cfg.MODEL.SEM_SEG_HEAD.FEATURE_ORDER = 'high2low'  # ['low2high', 'high2low'] high2low: from high level to low level
    cfg.MODEL.SEM_SEG_HEAD.SEM_THRESHOLD = 0.5 # threshold for semantic segmenatation mask
    
    #####################

    # OASDNet inference config
    cfg.MODEL.OASDNET.TEST = CN()
    cfg.MODEL.OASDNET.TEST.TEST_FOUCUS_ON_BOX = False
    cfg.MODEL.OASDNET.TEST.SEMANTIC_ON = True
    cfg.MODEL.OASDNET.TEST.INSTANCE_ON = False
    cfg.MODEL.OASDNET.TEST.PANOPTIC_ON = False
    cfg.MODEL.OASDNET.TEST.OBJECT_MASK_THRESHOLD = 0.0
    cfg.MODEL.OASDNET.TEST.OVERLAP_THRESHOLD = 0.0
    cfg.MODEL.OASDNET.TEST.SEM_SEG_POSTPROCESSING_BEFORE_INFERENCE = False
    cfg.MODEL.OASDNET.TEST.PANO_TRANSFORM_EVAL = True
    cfg.MODEL.OASDNET.TEST.PANO_TEMPERATURE = 0.06
    # cfg.MODEL.OASDNET.TEST.EVAL_FLAG = 1

    # Sometimes `backbone.size_divisibility` is set to 0 for some backbone (e.g. ResNet)
    # you can use this config to override
    cfg.MODEL.OASDNET.SIZE_DIVISIBILITY = 32

    # pixel decoder config
    cfg.MODEL.SEM_SEG_HEAD.MASK_DIM = 256
    # adding transformer in pixel decoder
    cfg.MODEL.SEM_SEG_HEAD.TRANSFORMER_ENC_LAYERS = 0
    # pixel decoder
    cfg.MODEL.SEM_SEG_HEAD.PIXEL_DECODER_NAME = "OASDEncoder"

    # transformer module
    cfg.MODEL.OASDNET.TRANSFORMER_DECODER_NAME = "OASDDecoder"

    # LSJ aug
    cfg.INPUT.IMAGE_SIZE = 1024
    cfg.INPUT.MIN_SCALE = 0.1
    cfg.INPUT.MAX_SCALE = 2.0

    # point loss configs
    # Number of points sampled during training for a mask point head.
    cfg.MODEL.OASDNET.TRAIN_NUM_POINTS = 112 * 112
    # Oversampling parameter for PointRend point sampling during training. Parameter `k` in the
    # original paper.
    cfg.MODEL.OASDNET.OVERSAMPLE_RATIO = 3.0
    # Importance sampling parameter for PointRend point sampling during training. Parametr `beta` in
    # the original paper.
    cfg.MODEL.OASDNET.IMPORTANCE_SAMPLE_RATIO = 0.75

    # swin transformer backbone
    cfg.MODEL.SWIN = CN()
    cfg.MODEL.SWIN.PRETRAIN_IMG_SIZE = 224
    cfg.MODEL.SWIN.PATCH_SIZE = 4
    cfg.MODEL.SWIN.EMBED_DIM = 96
    cfg.MODEL.SWIN.DEPTHS = [2, 2, 6, 2]
    cfg.MODEL.SWIN.NUM_HEADS = [3, 6, 12, 24]
    cfg.MODEL.SWIN.WINDOW_SIZE = 7
    cfg.MODEL.SWIN.MLP_RATIO = 4.0
    cfg.MODEL.SWIN.QKV_BIAS = True
    cfg.MODEL.SWIN.QK_SCALE = None
    cfg.MODEL.SWIN.DROP_RATE = 0.0
    cfg.MODEL.SWIN.ATTN_DROP_RATE = 0.0
    cfg.MODEL.SWIN.DROP_PATH_RATE = 0.3
    cfg.MODEL.SWIN.APE = False
    cfg.MODEL.SWIN.PATCH_NORM = True
    cfg.MODEL.SWIN.OUT_FEATURES = ["res2", "res3", "res4", "res5"]
    cfg.MODEL.SWIN.USE_CHECKPOINT = False

    cfg.Default_loading=True  # a bug in my d2. resume use this; if first time ResNet load, set it false

    # TEST
    cfg.TEST.MAX_NUM_TARGETS = 217 # max number of targets in an image of a dataset
    cfg.TEST.BEST_METRIC = -1.0

    #####################
    # MoE configs
    cfg.MODEL.MOE = CN()
    cfg.MODEL.MOE.ENCODER_MOS = True
    cfg.MODEL.MOE.ENCODER_MOE = True
    cfg.MODEL.MOE.DECODER_MOS = True
    cfg.MODEL.MOE.DECODER_MOE = True
    cfg.MODEL.MOE.NUM_EXPERTS = 4
    cfg.MODEL.MOE.K = 1
    cfg.MODEL.MOE.NOISY_GATING = True
    cfg.MODEL.MOE.W_TOPK_LOSS = 0.01
    cfg.MODEL.MOE.W_SWITCH_LOSS = 0.01
    cfg.MODEL.MOE.W_Z_LOSS = 0.01
    cfg.MODEL.MOE.ACC_AUX_LOSS = True
    cfg.MODEL.MOE.N_POINTS = [1, 2, 3, 4, 5, 6, 7, 8]
    cfg.MODEL.MOE.SHARED_GATE = True

    # ELSE configs
    cfg.MODEL._ELSE = CN()
    cfg.MODEL._ELSE.ENABLE = True
    cfg.MODEL._ELSE.IN_CHANNELS = 1
    cfg.MODEL._ELSE.OUT_CHANNELS = 1
    cfg.MODEL._ELSE.N_BINS = 8
    cfg.MODEL._ELSE.N_REGIONS = 4
    cfg.MODEL._ELSE.W_VAR_LOSS = 0.01
    cfg.MODEL._ELSE.W_GRADIENT_LOSS = 0.1
    cfg.MODEL._ELSE.W_COSINE_LOSS = 0.1
    cfg.MODEL._ELSE.G_KERNEL = 3
    cfg.MODEL._ELSE.SIGMA = 0.6
    cfg.MODEL._ELSE.VIS = False
    cfg.MODEL._ELSE.VIS_TEXT = False

    # Print Losses
    cfg.SOLVER.PRINT_PERIOD = 5
    cfg.SOLVER.LR_DROP_ITERS = [10000, 15000, 17500, 19000]   
    cfg.SOLVER.LR_MULTIPLIER = [1.0, 0.5, 0.25, 0.125, 0.1]
    
