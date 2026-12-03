"""训练模块：Stage-1 通用预训练、Stage-2 域适配、Stage-3 目标源精调。

三个阶段共用一个入口 run_stage.py（--stage 1|2|3）与同一套训练核心：模型、分词器、
训练器与损失的实现集中在 model.py、trainer.py 与 structure_tokens.py；三个源的文件名
与阶段命名集中在 sources.py。

各阶段的最终训练超参作为 scripts/02_finetune.sh 的默认值给出，取值见 README.md。
"""
