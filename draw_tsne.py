import numpy as np
import torch

from imports import *
from tqdm import tqdm
import matplotlib.pyplot as plt
import matplotlib.lines
import matplotlib
from project_config2 import training_config as config
from typing import List
from openTSNE import TSNE
from io_block import IO_block
import clip.clip

attack_descriptions = [
    # Spoof Face & External Attacks (General)
    "A spoofed face artifact: exhibits unnatural RGB texture, flat or inconsistent depth, and no living IR thermal pattern.",
    "An external spoofing medium: introduces a foreign material layer that disrupts biometric consistency across modalities.",

    # Attack Categories (3-8)
    "An internal body modification: alters appearance locally, creating mismatches between modified RGB and underlying depth/IR.",
    "A presentation media attack: the face is displayed through a secondary screen or surface, flattening depth and adding screen glare in RGB.",
    "A physical disguise attack: worn accessories create unnatural occlusions and hard edges in both RGB and depth imagery.",
    "A partial occlusion attack: blocks facial regions, causing data loss and abrupt depth discontinuities in those areas.",
    "An appearance modification: alters surface properties in RGB, but the underlying 3D face geometry and thermal properties remain detectable.",

    # Core Attack Types (9-11)
    "A paper print attack: flat in depth, shows paper grain and ink dots in RGB, and is thermally cold in IR.",
    "A digital replay attack: source is a display, introducing pixel grid, moire patterns in RGB, and a perfectly flat depth map.",
    "A wearable mask attack: a full 3D shell with artificial skin texture in RGB, rigid depth surface, and insulating thermal properties in IR.",

    # Specific Attack Subtypes (12-43)
    # 假头、饰品、局部遮挡
    "A fake head mannequin: complete but static 3D form, lacking micro-details in RGB and any vital heat signature in IR.",
    "An accessory disguise: adds non-facial objects (e.g., hats, glasses) that create unnatural silhouettes and depth occlusions.",
    "An eyeglasses occlusion: creates reflections in RGB and specular highlights, while blocking or distorting depth and IR data for the eyes.",
    "A cut-paper occlusion: a flat paper patch attached to the face, creating a sharp depth discontinuity and unnatural RGB texture.",
    "A 'funny eye' occlusion: uses cartoonish props that severely disrupt the continuity and semantic meaning of facial regions across all modalities.",

    # 化妆与纹身
    "A cosmetic makeup attack: alters color and texture in RGB, but the fundamental 3D facial geometry and thermal map are unaltered.",
    "A facial tattoo attack: adds ink patterns visible in RGB, which do not change the underlying skin's depth profile or thermal radiation.",

    # 打印攻击细分
    "A flat print attack: a 2D paper sheet, completely flat in depth, with no thermal presence.",
    "A wrapped print attack: a 2D print curved around an object, resulting in a simple, non-facial depth shape and distorted RGB texture.",
    "A cut-out print attack: an incomplete 2D facial print, missing surrounding context, leading to an incomplete and flat depth map.",
    "An inkjet print attack: shows visible dye-based ink droplets on paper under close RGB inspection, ambient temperature in IR.",
    "A laserjet print attack: exhibits toner fusing gloss on paper in RGB, ambient temperature in IR.",

    # 重放攻击细分 (设备)
    "A tablet replay attack: face shown on a tablet LCD/OLED screen, with glass surface reflections in RGB and a flat, rectangular depth profile.",
    "A smartphone replay attack: a small-scale digital replay, with visible pixel structure and a cold, flat glass surface.",
    "A computer monitor replay: a large digital replay, potentially with screen refresh artifacts in RGB and a uniform large flat plane in depth.",
    "A laptop replay attack: similar to monitor, with added heat emission from the device chassis potentially visible in IR around the face area.",

    # 面具与道具
    "A flexible mask attack: made of silicone or latex, showing elastic deformation but lacking fine skin details and natural IR emission.",
    "A rigid mask attack: made of hard materials like resin or plastic, completely immobile with a glossy or painted RGB surface.",
    "A paper glasses attack: a lightweight prop made of paper or cardstock, creating very thin, geometrically simple occlusions.",

    # 假发
    "A wig attack: synthetic or real hair not growing from the scalp, creating an anomalous hairline texture in RGB and possibly abnormal depth volume.",

    # 化妆细分
    "A beauty makeup attack: enhances or standardizes appearance in RGB without masking the live skin's dynamic thermal and 3D properties.",
    "An impersonation makeup attack: aims to mimic another person's RGB appearance, constrained by the wearer's immutable bone structure in depth.",
    "An obfuscation makeup attack: uses extreme colors/patterns to disrupt automated RGB analysis, while depth and IR data remain valid biometric signals.",

    # 面具材料细分 (核心：材料决定模态特征)
    "A silicone flexible mask attack: high elasticity, skin-like sheen in RGB, retains heat and blocks true facial IR emission.",
    "A hard resin rigid mask attack: heavy, immobile, with a perfectly smooth and often shiny surface that reflects light unnaturally in RGB.",
    "A paper rigid mask attack: lightweight and opaque, shows paper fiber texture in RGB and provides no thermal insulation.",
    "A cut-paper rigid mask attack: a crude assembly of flat paper pieces, creating a fragmented, angular, and non-anatomical depth map.",
    "A plastic rigid mask attack: lightweight, often with molded features, shows uniform plastic texture and color in RGB.",
    "A mannequin rigid mask attack: a generic, idealized human head form with glossy paint, lacking any personalized facial details in all modalities.",
    "A transparent rigid mask attack: a see-through plastic shell that superimposes an additional layer over the real face, distorting all modalities.",
    "A plaster rigid mask attack: heavy, matte-finish, effectively blocks all genuine facial thermal radiation and has a coarse RGB texture.",
    "A latex rigid mask attack: thin, stretchable, can mimic skin folds but produces a uniform, non-perspiring thermal signature in IR."
]

real_descriptions_2 = [
    "A living human face with natural skin texture, continuous depth contours, and uniform thermal signatures in IR.",
    "Authentic face showing subtle micro-movements, organic depth gradients, and biologically plausible heat patterns.",
    "Genuine biometric sample: RGB shows sub-surface scattering, depth map is smoothly continuous, IR reflects blood flow.",
    "Live human tissue: exhibits spontaneous physiological dynamics, a coherent 3D structure, and endogenous thermal emission.",
    "A live human face with dynamic micro-expressions, yielding time-varying features in RGB and depth, while IR captures heart-induced thermal fluctuations.",
    "Genuine face characterized by natural skin reflectance properties, including subsurface scattering and oil-induced specularities, alongside a continuous 3D mesh and warm IR signature.",
    "Biologically active face: shows involuntary movements like pulse-induced skin vibrations, with depth contours consistent with musculoskeletal structure and IR emissions correlating with blood perfusion.",
    "Authentic live capture: RGB imagery reveals fine details such as pores and peach fuzz, depth sensing indicates soft tissue compliance, and IR thermography displays a symmetrical heat pattern.",
    # "Human face in vivo: exhibits physiological liveness cues such as spontaneous smiling or eye blinking, resulting in multimodal consistency and natural artifact absence.",
    "Real facial biometrics: presents a holistic integration of RGB texture with underlying depth geometry and thermal radiation, all conforming to biological norms.",
    "Living face with natural skin elasticity: RGB shows subtle deformation from facial movements, depth maps capture smooth curvature, and IR indicates metabolic heat production.",
    "Authentic human subject: displays real-time physiological responses like pupillary dilation and skin blush, with coherent data across RGB, depth, and IR modalities.",
    "Live facial scan: exhibits natural textural variations from skin pores and wrinkles in RGB, anatomically accurate depth gradients, and IR signatures reflecting cardiovascular activity."
]

# draw tsne by input feature directly
def visualize_feature(features, legends, figure_name):
    tsne_embedding = embedding_tsne(features)
    fig, ax = plt.subplots(figsize=(8, 8))
    fig, ax = plot(x=tsne_embedding, y=legends, alpha=0.75, ax=ax, fig=fig)
    plt.savefig("./figures/" + figure_name)

def visualize_texts(model, real_texts, spoof_texts, figure_name):
    spoof_texts = clip.tokenize(spoof_texts).cuda(device=config.gpu[0])  # tokenize
    real_texts = clip.tokenize(real_texts).cuda(device=config.gpu[0])  # tokenize
    spoof_class_embeddings = model.module.clip.encode_text(spoof_texts).cuda(device=config.gpu[0], non_blocking=True)  # [x1,d]
    real_class_embeddings = model.module.clip.encode_text(real_texts).cuda(device=config.gpu[0], non_blocking=True)
    features = torch.cat([real_class_embeddings, spoof_class_embeddings], dim=0).detach().cpu().numpy()
    tsne_embedding = embedding_tsne(features, 15)
    num_real = real_class_embeddings.shape[0]
    num_spoof = spoof_class_embeddings.shape[0]
    legends = ['real'] * num_real + ['spoof'] * num_spoof
    fig, ax = plt.subplots()
    fig, ax = plot(x=tsne_embedding, y=legends, alpha=0.60, ax=ax, fig=fig, s=4)
    plt.savefig("./figures/text-" + figure_name)

# draw tsne while training
def visualize_model_after_training(model, dataset_list, tag_list, per_sample_num, figure_name):
    """
    dataset_list: [train_datasets, test_datasets],
    tag_list: [train_datasets_str, test_datasets_str]
    per_sample_num: draw num of each "datasets"(train_datasets or test_datasets),
    io_block: the logger and tensorboard writer
    """

    trained_x_cls = []
    trained_x_patch = []
    y1 = []
    y2 = []
    for dataset, tag in zip(dataset_list, tag_list):
        indices = torch.randperm(len(dataset))[:min(per_sample_num, len(dataset))]
        subset = Subset(dataset, indices)

        dataloader = DataLoader(subset, batch_size=config.batchsize, shuffle=True,
                                num_workers=config.num_worker)

        batch_sum = 0
        loop = tqdm(enumerate(dataloader), total=len(dataloader), position=0)
        loop.set_description(f'{tag}_visualize')
        for batch_index, sample in loop:
            ###########################################
            '''          get input data             '''
            ###########################################
            spoof_label = sample['spoofing_label'].cuda(config.gpu[0])  # [batch_size]

            inputs_rgb = sample['image_x']  # [batch_size,3,224,224]
            inputs_depth = sample['image_x_depth']  # [batch_size,3,224,224]
            inputs_ir = sample['image_x_ir']  # [batch_size,3,224,224]
            domain = sample["domain"]

            ###########################################
            '''          front forward              '''
            ###########################################
            with torch.no_grad():

                logits = model(inputs_rgb, inputs_depth, inputs_ir, domain=domain)
                features_cls = logits['features']
                features_patch = logits['patch_features']

                trained_x_cls.extend(features_cls.cpu().numpy())
                trained_x_patch.extend(features_patch.cpu().numpy())
                y1.extend([f'{tag}_' + ('live' if label else 'spoof') for label in spoof_label.cpu().numpy()])
                y2.extend(['live' if label else 'spoof' for label in spoof_label.cpu().numpy()])

    # plot tsne
    tsne_embedding_trained = embedding_tsne(trained_x_cls, 50)
    fig, ax = plt.subplots()
    fig, ax = plot(x=tsne_embedding_trained, y=y1, alpha=0.60, ax=ax, fig=fig, s=1)
    plt.savefig("./figures/" + figure_name)
    tsne_embedding_trained = embedding_tsne(trained_x_patch, 50)
    fig, ax = plt.subplots()
    fig, ax = plot(x=tsne_embedding_trained, y=y1, alpha=0.60, ax=ax, fig=fig, s=1)
    plt.savefig("./figures/patch-" + figure_name)

def visualize_texts_and_datasets(model, real_texts, spoof_texts, figure_name, dataset_list, tag_list, per_sample_num):
    spoof_texts = clip.tokenize(spoof_texts).cuda(device=config.gpu[0])  # tokenize
    real_texts = clip.tokenize(real_texts).cuda(device=config.gpu[0])  # tokenize
    spoof_class_embeddings = model.module.clip.encode_text(spoof_texts).cuda(device=config.gpu[0], non_blocking=True)  # [x1,d]
    real_class_embeddings = model.module.clip.encode_text(real_texts).cuda(device=config.gpu[0], non_blocking=True)
    text_features = torch.cat([real_class_embeddings, spoof_class_embeddings], dim=0).detach().cpu().numpy()
    num_real = real_class_embeddings.shape[0]
    num_spoof = spoof_class_embeddings.shape[0]
    legends = ['text_real'] * num_real + ['text_spoof'] * num_spoof

    trained_x = []
    y1 = []
    y2 = []
    for dataset, tag in zip(dataset_list, tag_list):
        indices = torch.randperm(len(dataset))[:min(per_sample_num, len(dataset))]
        subset = Subset(dataset, indices)

        dataloader = DataLoader(subset, batch_size=config.batchsize, shuffle=True,
                                num_workers=config.num_worker)

        batch_sum = 0
        loop = tqdm(enumerate(dataloader), total=len(dataloader), position=0)
        loop.set_description(f'{tag}_visualize')
        for batch_index, sample in loop:
            ###########################################
            '''          get input data             '''
            ###########################################
            spoof_label = sample['spoofing_label'].cuda(config.gpu[0])  # [batch_size]

            inputs_rgb = sample['image_x']  # [batch_size,3,224,224]
            inputs_depth = sample['image_x_depth']  # [batch_size,3,224,224]
            inputs_ir = sample['image_x_ir']  # [batch_size,3,224,224]
            domain = sample["domain"]

            ###########################################
            '''          front forward              '''
            ###########################################
            with torch.no_grad():
                logits = model(inputs_rgb, inputs_depth, inputs_ir, domain=domain)
                features_output = logits['features']
                # features_output = logits['patch_features']

                trained_x.extend(features_output.cpu().numpy())
                y1.extend([f'{tag}_' + ('live' if label else 'spoof') for label in spoof_label.cpu().numpy()])
                # y2.extend(['live' if label else 'spoof' for label in spoof_label.cpu().numpy()])

    # plot tsne
    trained_x.extend(text_features)
    y1.extend(legends)
    # fig_trained1, ax = plot_tsne(trained_x, y1, y2)
    # plt.savefig("./figures/" + figure_name)
    # plt.savefig("./figures/patch-" + figure_name)
    tsne_embedding_trained = embedding_tsne(trained_x, 50)
    fig, ax = plt.subplots()
    fig, ax = plot(x=tsne_embedding_trained, y=y1, alpha=0.75, ax=ax, fig=fig)
    plt.savefig("./figures/text_and_data-" + figure_name)


def plot_tsne(x, y1, y2):
    tsne_embedding_trained = embedding_tsne(x, 15)

    # fig_trained, ax = plt.subplots(1, 2, figsize=(16, 8))
    fig_trained, ax = plt.subplots()
    # fig_trained, ax[0] = plot(x=tsne_embedding_trained, y=y1, alpha=0.75, ax=ax[0], fig=fig_trained)
    # fig_trained, ax[1] = plot(x=tsne_embedding_trained, y=y2, alpha=0.75, ax=ax[1], fig=fig_trained)

    fig_trained, ax = plot(x=tsne_embedding_trained, y=y1, alpha=0.75, ax=ax, fig=fig_trained)
    return fig_trained, ax


def embedding_tsne(x: List[np.ndarray] | np.ndarray, perplexity):
    if isinstance(x, list):
        # x = np.concatenate(x, axis=0)
        x = np.stack(x)
    tsne = TSNE(
        perplexity=perplexity,
        metric="cosine",
        n_jobs=32,
        random_state=42,
        verbose=True,
    )

    embedding_xxx = tsne.fit(x)
    return embedding_xxx


def plot(
        x,
        y,
        fig=None,
        ax=None,
        title=None,
        draw_legend=True,
        draw_centers=False,
        draw_cluster_labels=False,
        colors=None,
        legend_kwargs=None,
        label_order=None,
        **kwargs
):
    """
        绘制t-SNE降维后的散点图，支持自定义样式、图例、聚类中心等
        参数说明：
        x: np.ndarray - t-SNE降维后的二维特征坐标，形状为[n_samples, 2]
        y: List/ndarray - 每个样本对应的标签（如'train_live'/'test_spoof'等），长度为n_samples
        fig: plt.Figure - 可选，预先创建的画布对象，若为None则新建
        ax: plt.Axes - 可选，预先创建的坐标轴对象，若为None则新建
        title: str - 可选，图表标题
        draw_legend: bool - 是否绘制图例，默认True
        draw_centers: bool - 是否绘制每个类别的聚类中心（中位数坐标），默认False
        draw_cluster_labels: bool - 是否在聚类中心旁绘制类别标签，默认False（需draw_centers=True才生效）
        colors: dict - 可选，自定义类别-颜色映射（如{'train_live':'red', 'test_spoof':'blue'}）
        legend_kwargs: dict - 可选，传递给plt.legend的额外参数（如位置、字体大小等）
        label_order: List - 可选，图例中类别显示的顺序
        **kwargs: 可选，传递给scatter的额外参数（如alpha透明度、s散点大小）
        返回值：
        fig: plt.Figure - 绘制好的画布对象
        ax: plt.Axes - 绘制好的坐标轴对象
    """
    # 1. 初始化画布和坐标轴：若未传入则新建8x8的画布
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 8))

    # 2. 设置图表标题（若有）
    if title is not None:
        ax.set_title(title)

    # 3. 提取散点绘制参数：默认透明度0.6，散点大小10，支持通过kwargs覆盖
    plot_params = {"alpha": kwargs.get("alpha", 0.6), "s": kwargs.get("s", 10)}

    # 4. 确定类别顺序和列表
    # 若指定了label_order，则按该顺序筛选出存在的类别（保证图例顺序可控）
    if label_order is not None:
        # 验证label_order中的类别都在y的唯一值中
        assert all(np.isin(np.unique(y), label_order))
        # 按label_order顺序提取实际存在的类别
        classes = [l for l in label_order if l in np.unique(y)]
    else:
        # 未指定顺序则直接提取y的唯一类别（默认按出现顺序）
        classes = np.unique(y)

    # 5. 设置颜色映射：若未自定义则使用matplotlib默认配色方案
    if colors is None:
        # 获取matplotlib默认的颜色循环配置
        default_colors = matplotlib.rcParams["axes.prop_cycle"]
        # 为每个类别分配默认颜色，形成{类别: 颜色}的字典
        colors = {k: v["color"] for k, v in zip(classes, default_colors())}

    # 6. 为每个样本匹配对应的颜色（按y中的标签从colors字典取值）
    point_colors = list(map(colors.get, y))

    # 7. 绘制核心散点图：rasterized=True提升渲染效率，plot_params包含透明度/大小
    ax.scatter(x[:, 0], x[:, 1], c=point_colors, rasterized=True, **plot_params)

    # 8. 绘制聚类中心（中位数坐标）：若draw_centers=True
    if draw_centers:
        centers = []
        # 遍历每个类别，计算该类别所有样本坐标的中位数（作为聚类中心）
        for yi in classes:
            mask = yi == y  # 生成该类别的样本掩码
            centers.append(np.median(x[mask, :2], axis=0))  # 计算二维坐标的中位数
        centers = np.array(centers)  # 转换为数组，形状[n_classes, 2]

        # 为聚类中心匹配对应类别的颜色
        center_colors = list(map(colors.get, classes))
        # 绘制聚类中心：大小48，不透明，黑色边框突出显示
        ax.scatter(
            centers[:, 0], centers[:, 1], c=center_colors, s=48, alpha=1, edgecolor="k"
        )

        # 9. 在聚类中心旁绘制类别标签：若draw_cluster_labels=True
        if draw_cluster_labels:
            for idx, label in enumerate(classes):
                # 在中心坐标的y轴上方2.2个单位绘制标签，居中对齐
                ax.text(
                    centers[idx, 0],
                    centers[idx, 1] + 2.2,
                    label,
                    fontsize=kwargs.get("fontsize", 6),
                    horizontalalignment="center",
                )

    # 10. 隐藏坐标轴刻度和边框：让t-SNE图更简洁
    ax.set_xticks([]), ax.set_yticks([]), ax.axis("off")

    # 11. 绘制图例：若draw_legend=True
    if draw_legend:
        # 构建图例的每个条目（用方形标记，匹配对应类别颜色，黑色边框）
        legend_handles = [
            matplotlib.lines.Line2D(
                [],  # 无线条（仅标记）
                [],
                marker="s",  # 方形标记（匹配散点）
                color="w",  # 线条颜色透明
                markerfacecolor=colors[yi],  # 标记填充色匹配类别
                ms=10,  # 标记大小
                alpha=1,  # 不透明
                linewidth=0,  # 无线条
                label=yi,  # 图例标签
                markeredgecolor="k",  # 标记黑色边框
            )
            for yi in classes
        ]
        # 图例默认参数：右上位置，无框架，紧贴画布边缘
        legend_kwargs_ = dict(loc="upper right", bbox_to_anchor=(1.1, 1.15), frameon=False, )
        # 若传入了自定义图例参数，则覆盖默认值
        if legend_kwargs is not None:
            legend_kwargs_.update(legend_kwargs)
        # 添加图例到坐标轴
        ax.legend(handles=legend_handles, **legend_kwargs_)

    # 12. 返回绘制好的画布和坐标轴对象
    return fig, ax


if __name__ == "__main__":
    from imports import *
    from project_config2 import training_config as config
    from data_preload_preprocess.train_dataset import Flexible_Multi_Domain_Spoofing_train
    from data_preload_preprocess.test_dataset import Flexible_Multi_Domain_Spoofing_valtest
    from data_preload_preprocess.RandomHorizontalFlip import RandomHorizontalFlip
    from data_preload_preprocess.ToTensor import ToTensor
    from data_preload_preprocess.normalization import Normaliztion
    from models2.v13.model import model as model_v13

    # model = model_v6().cpu()
    # live_text_embeddings = model.real_class_embeddings
    # spoof_text_embeddings = model.spoof_class_embeddings
    # x_input = [live_text_embeddings.cpu().numpy(), spoof_text_embeddings.cpu().numpy()]
    # y_input = ['live'] * live_text_embeddings.shape[0] + ['spoof'] * spoof_text_embeddings.shape[0]
    # print(x_input)
    # print(y_input)
    # visualize_feature(x_input, y_input, "text_embedding_tsne2")

    ###########################################
    '''                init data            '''
    ###########################################
    train_data = Flexible_Multi_Domain_Spoofing_train(
        config.train,
        transforms.Compose([RandomHorizontalFlip(),
                            ToTensor(), Normaliztion()])
    )
    test_data = Flexible_Multi_Domain_Spoofing_valtest(
        config.test,
        transforms.Compose([Normaliztion(), ToTensor()])
    )

    ###########################################
    '''                init model          '''
    ###########################################
    hparams = {
        'train': config.train,
        'test': config.test,
    }
    run_name = config.model + "#"
    for k, v in hparams.items():
        run_name += f"{k}-{v}#"

    model = model_v13()
    model = model.cuda(config.gpu[0])
    # weight_dir = "/data/chiqingyong/projects/project/logs_and_saves2/v13#preprocess_test1_3train1test#label-full_train#train-['CeFA', 'USC', 'SURF']#test-['WMCA']#/model.pth"
    # weight_dir = "/data/chiqingyong/projects/project/logs_and_saves2/v13#preprocess_test1_3train1test#label-full_train#train-['CeFA', 'USC', 'WMCA']#test-['SURF']#/model.pth"
    # weight_dir = "/data/chiqingyong/projects/project/logs_and_saves2/v13#preprocess_test1_3train1test#label-full_train#train-['CeFA', 'WMCA', 'SURF']#test-['USC']#/model.pth"
    weight_dir = "/data/chiqingyong/projects/project/logs_and_saves2/v13#preprocess_test1_3train1test#label-full_train#train-['WMCA', 'USC', 'SURF']#test-['CeFA']#/model.pth"
    model.load_state_dict(torch.load(weight_dir, map_location="cuda:" + str(config.gpu[0])))
    model = torch.nn.DataParallel(model, config.gpu)
    model.eval()
    visualize_model_after_training(
        model,
        [train_data, test_data],
        [str(config.train), str(config.test)],
        1500,
        run_name,
    )
    visualize_texts(
        model,
        real_descriptions_2,
        attack_descriptions,
        run_name
    )
    # visualize_texts_and_datasets(
    #     model,
    #     real_descriptions_2,
    #     attack_descriptions,
    #     run_name,
    #     [train_data, test_data],
    #     [str(config.train), str(config.test)],
    #     800
    # )

