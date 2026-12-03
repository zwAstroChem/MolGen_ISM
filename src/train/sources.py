"""三个源（IRC+10216 / TMC-1 / L483）的文件名与阶段命名。

约定：
  * Stage-2 训练集 = 全探测主表 − 目标源（leave-one-out）
  * Stage-3 训练集 = 目标源已探测清单
  * --training_stage 的取值会写入 checkpoint，变更后与已有权重不再对应
"""

SOURCE_ORDER = ('irc', 'tmc1', 'l483')

# 源名 → 输出目录/日志里用的标签
SOURCE_TAGS = {'irc': 'IRC', 'tmc1': 'TMC', 'l483': 'L483'}

# Stage-1：通用预训练集（不分源）
STAGE1_DATA_SUBDIR = 'stage1_qm9'
STAGE1_DATA_FILE = 'stage1_qm9_downsampled_v2_with_poolA_clean.txt'
STAGE1_TRAINING_STAGE = 'stage1_general_pretrain'

# Stage-2：目标源的 leave-one-out 集
STAGE2_DATA_SUBDIR = 'stage2_astro'
STAGE2_DATA = {
    'irc': 'all_detected_noIRC.txt',
    'tmc1': 'all_detected_noTMC.txt',
    'l483': 'all_detected_noL483.txt',
}
STAGE2_TRAINING_STAGE = 'stage2_astro_domain_adapt'

# Stage-3：目标源自身清单
STAGE3_DATA_SUBDIR = 'stage3_targets'
STAGE3_DATA = {
    'irc': 'IRC_Detected.txt',
    'tmc1': 'TMC_1.txt',
    'l483': 'L483.txt',
}
STAGE3_TRAINING_STAGE = {
    'irc': 'stage3_irc_finetune',
    'tmc1': 'stage3_tmc_finetune',
    'l483': 'stage3_l483_finetune',
}


def check_source(source):
    """校验源名，失败时给出与旧入口脚本一致的中文报错。"""
    if source not in SOURCE_TAGS:
        raise SystemExit('[错误] --source 只支持 irc / tmc1 / l483，收到: %s' % source)
    return source
