import colorsys
import copy
from os.path import abspath, dirname, join
from typing import List

import cv2
import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
from PIL import Image, ImageDraw
from matplotlib.patches import Rectangle
from openTSNE import TSNE

FILE_DIR = dirname(abspath(__file__))
DATA_DIR = join(FILE_DIR, "data")

from bytecode import Bytecode, Instr


class get_local(object):
    cache = {}
    is_activate = False

    def __init__(self, varname):
        self.varname = varname

    def __call__(self, func):
        if not type(self).is_activate:
            return func

        type(self).cache[func.__qualname__] = []
        c = Bytecode.from_code(func.__code__)
        extra_code = [
                         Instr('STORE_FAST', '_res'),
                         Instr('LOAD_FAST', self.varname),
                         Instr('STORE_FAST', '_value'),
                         Instr('LOAD_FAST', '_res'),
                         Instr('LOAD_FAST', '_value'),
                         Instr('BUILD_TUPLE', 2),
                         Instr('STORE_FAST', '_result_tuple'),
                         Instr('LOAD_FAST', '_result_tuple'),
                     ]
        c[-1:-1] = extra_code
        func.__code__ = c.to_code()

        def wrapper(*args, **kwargs):
            res, values = func(*args, **kwargs)
            type(self).cache[func.__qualname__].append(values.detach().cpu().numpy())
            return res
        return wrapper

    @classmethod
    def clear(cls):
        for key in cls.cache.keys():
            cls.cache[key] = []

    @classmethod
    def activate(cls):
        cls.is_activate = True


def grid_show(to_shows, cols,show=False):
    rows = (len(to_shows) - 1) // cols + 1
    it = iter(to_shows)
    fig, axs = plt.subplots(rows, cols, figsize=(rows * 8.5, cols * 2))
    for i in range(rows):
        for j in range(cols):
            try:
                image, title = next(it)
            except StopIteration:
                image = np.zeros_like(to_shows[0][0])
                title = 'pad'
            axs[i, j].imshow(image)
            axs[i, j].set_title(title)
            axs[i, j].set_yticks([])
            axs[i, j].set_xticks([])
    if show:
        plt.show()
    return fig


def visualize_head(att_map):
    ax = plt.gca()
    # Plot the heatmap
    im = ax.imshow(att_map)
    # Create colorbar
    cbar = ax.figure.colorbar(im, ax=ax)
    plt.show()


def visualize_heads(att_map, cols):
    att_map_copy = copy.deepcopy(att_map)
    to_shows = []
    att_map_copy = att_map_copy.squeeze()
    for i in range(att_map_copy.shape[0]):
        to_shows.append((att_map_copy[i], f'Head {i}'))
    average_att_map = att_map_copy.mean(axis=0)
    to_shows.append((average_att_map, 'Head Average'))
    fig = grid_show(to_shows, cols=cols)
    return fig


def gray2rgb(image):
    return np.repeat(image[..., np.newaxis], 3, 2)


def cls_padding(image, mask, cls_weight, grid_size):
    if not isinstance(grid_size, tuple):
        grid_size = (grid_size, grid_size)

    image = np.array(image)

    H, W = image.shape[:2]
    delta_H = int(H / grid_size[0])
    delta_W = int(W / grid_size[1])

    padding_w = delta_W
    padding_h = H
    padding = np.ones_like(image) * 255
    padding = padding[:padding_h, :padding_w]

    padded_image = np.hstack((padding, image))
    padded_image = Image.fromarray(padded_image)
    draw = ImageDraw.Draw(padded_image)
    draw.text((int(delta_W / 4), int(delta_H / 4)), 'CLS', fill=(0, 0, 0))  # PIL.Image.size = (W,H) not (H,W)

    mask = mask / max(np.max(mask), cls_weight)
    cls_weight = cls_weight / max(np.max(mask), cls_weight)

    if len(padding.shape) == 3:
        padding = padding[:, :, 0]
        padding[:, :] = np.min(mask)
    mask_to_pad = np.ones((1, 1)) * cls_weight
    mask_to_pad = Image.fromarray(mask_to_pad)
    mask_to_pad = mask_to_pad.resize((delta_W, delta_H))
    mask_to_pad = np.array(mask_to_pad)

    padding[:delta_H, :delta_W] = mask_to_pad
    padded_mask = np.hstack((padding, mask))
    padded_mask = padded_mask

    meta_mask = np.zeros((padded_mask.shape[0], padded_mask.shape[1], 4))
    meta_mask[delta_H:, 0: delta_W, :] = 1

    return padded_image, padded_mask, meta_mask


def visualize_grid_to_grid_with_cls(att_map, grid_index, image, grid_size=14, alpha=0.6):
    if not isinstance(grid_size, tuple):
        grid_size = (grid_size, grid_size)

    attention_map = att_map[grid_index]
    cls_weight = attention_map[0]

    mask = attention_map[1:].reshape(grid_size[0], grid_size[1])
    mask = Image.fromarray(mask).resize((image.size))

    padded_image, padded_mask, meta_mask = cls_padding(image, mask, cls_weight, grid_size)

    if grid_index != 0:  # adjust grid_index since we pad our image
        grid_index = grid_index + (grid_index - 1) // grid_size[1]

    grid_image = highlight_grid(padded_image, [grid_index], (grid_size[0], grid_size[1] + 1))

    fig, ax = plt.subplots(1, 2, figsize=(10, 7))
    fig.tight_layout()

    ax[0].imshow(grid_image)
    ax[0].axis('off')

    ax[1].imshow(grid_image)
    ax[1].imshow(padded_mask, alpha=alpha, cmap='rainbow')
    ax[1].imshow(meta_mask)
    ax[1].axis('off')


def visualize_grid_to_grid(att_map, grid_index, image, grid_size=14, alpha=0.6,show=False):
    if not isinstance(grid_size, tuple):
        grid_size = (grid_size, grid_size)

    H, W = att_map.shape
    with_cls_token = False

    # grid_image = highlight_grid(image, [grid_index], grid_size)
    grid_image = image

    mask = att_map[grid_index].reshape(grid_size[0], grid_size[1])
    mask = Image.fromarray(mask).resize((image.size))

    fig, ax = plt.subplots(1, 2, figsize=(10, 7))
    fig.tight_layout()

    ax[0].imshow(grid_image)
    ax[0].axis('off')

    ax[1].imshow(grid_image)
    ax[1].imshow(mask / np.max(mask), alpha=alpha, cmap='rainbow')
    ax[1].axis('off')

    if show:
        plt.show()
    return fig



def highlight_grid(image, grid_indexes, grid_size=14):
    if not isinstance(grid_size, tuple):
        grid_size = (grid_size, grid_size)

    W, H = image.size
    h = H / grid_size[0]
    w = W / grid_size[1]
    image = image.copy()
    for grid_index in grid_indexes:
        x, y = np.unravel_index(grid_index, (grid_size[0], grid_size[1]))
        a = ImageDraw.ImageDraw(image)
        a.rectangle([(y * w, x * h), (y * w + w, x * h + h)], fill=None, outline='red', width=2)
    return image
def generate_unique_colors(classes):
    """
    为每个类别生成一个唯一的颜色代码，并根据关键字分配冷暖色系。

    :param classes: 类别名称的列表。
    :return: 每个类别的名称到颜色代码的字典映射。
    """
    color_dict = {}
    warm_colors = set()
    cool_colors = set()

    for yi in classes:
        if 'live' in yi:
            hue = np.random.uniform(0.4, 0.6)
            color_set = warm_colors
        elif 'spoof' in yi:
            # 为 'spoof' 分配冷色系颜色
            hue = np.random.uniform(0.0, 0.2)
            color_set = cool_colors
        else:

            hue = np.random.uniform(0, 1)
            color_set = warm_colors

        saturation = 1.0
        value = 1.0

        while True:
            rgb = colorsys.hsv_to_rgb(hue, saturation, value)
            rgb_int = tuple(int(x * 255) for x in rgb)
            color_code = "#{:02x}{:02x}{:02x}".format(*rgb_int)
            if color_code not in color_set:
                break

        color_set.add(color_code)

        color_dict[yi] = color_code

    return color_dict


def tensor2img(x):
    img = []
    for b in x:
        org_img = b.data.cpu().numpy() * 128 + 127.5
        org_img = org_img.transpose((1, 2, 0)).astype(np.uint8)
        org_img = cv2.cvtColor(org_img, cv2.COLOR_BGR2RGB)
        img.append(org_img)
    img = np.stack(img,axis=0)
    return img

def DeNormalize(aug_tensor):
    aug_tensor = aug_tensor.cpu().data.numpy() * 128 + 127.5
    aug_tensor = aug_tensor.transpose((1, 2, 0)).astype(np.uint8)
    # aug_tensor = cv2.cvtColor(aug_tensor, cv2.COLOR_BGR2RGB)
    return aug_tensor


def batch_image_label_overlay(images, pred_labels, true_labels, modal_names, max_show_rows=3):
    # images [num_modals, batch, channel, height, width]
    # labels [batch, 1]
    num_modals = images.shape[0]
    num_images = images.shape[1]
    # 确保 max_show_rows 不超过 num_images
    max_show_rows = min(max_show_rows, num_images)
    # 选择要显示的图像行数
    images = images[:, :max_show_rows, :, :, :]
    _, img_height, img_width = images[0].shape[1:]

    # 初始化画布，确保第一行用于模态名，第一列用于标签
    fig, axes = plt.subplots(max_show_rows + 1, num_modals + 1,
                             figsize=(img_height / (max_show_rows + 1) / 10, img_width / (num_modals + 1) / 10))

    # 在第一行第一列设置模态名
    axes[0, 0].text(0.5, 0.5, 'Modality Names', ha='center', va='center')
    axes[0, 0].axis('off')

    # 在第一行设置模态名
    for j in range(num_modals):
        axes[0, j + 1].text(0.5, 0.5, modal_names[j], ha='center', va='center')
        axes[0, j + 1].axis('off')

    # 在第一列设置标签
    for i in range(max_show_rows):
        axes[i + 1, 0].text(0.5, 0.5,
                            f'Pred: {"live" if pred_labels[i] == 1 else "spoof"}\nTrue: {"live" if true_labels[i] else "spoof"}',
                            ha='center', va='center')
        axes[i + 1, 0].axis('off')

    # 循环批次并将图像和标签拼接在一起
    for i in range(1, max_show_rows + 1):
        for j in range(1, num_modals + 1):
            # 提取当前模态的图像
            img = DeNormalize(images[j - 1, i - 1, :, :, :])

            # 显示当前模态的图像
            axes[i, j].imshow(img)
            axes[i, j].axis('off')

    # 调整子图间距
    plt.tight_layout()

    # 显示画布
    # plt.show()

    return fig, axes


def calculate_cpm(x, axis=1):
    """Calculate counts-per-million on data where the rows are genes.

    Parameters
    ----------
    x : array_like
    axis : int
        Axis accross which to compute CPM. 0 for genes being in rows and 1 for
        genes in columns.

    """
    normalization = np.sum(x, axis=axis)
    # On sparse matrices, the sum will be 2d. We want a 1d array
    normalization = np.squeeze(np.asarray(normalization))
    # Straight up division is not an option since this will form a full dense
    # matrix if `x` is sparse. Divison can be expressed as the dot product with
    # a reciprocal diagonal matrix
    normalization = sp.diags(1 / normalization, offsets=0)
    if axis == 0:
        cpm_counts = np.dot(x, normalization)
    elif axis == 1:
        cpm_counts = np.dot(normalization, x)
    return cpm_counts * 1e6


def log_normalize(data):
    """Perform log transform log(x + 1).

    Parameters
    ----------
    data : array_like

    """
    if sp.issparse(data):
        data = data.copy()
        data.data = np.log2(data.data + 1)
        return data

    return np.log2(data.astype(np.float64) + 1)


def pca(x, n_components=50):
    if sp.issparse(x):
        x = x.toarray()
    U, S, V = np.linalg.svd(x, full_matrices=False)
    U[:, np.sum(V, axis=1) < 0] *= -1
    x_reduced = np.dot(U, np.diag(S))
    x_reduced = x_reduced[:, np.argsort(S)[::-1]][:, :n_components]
    return x_reduced


def select_genes(
        data,
        threshold=0,
        atleast=10,
        yoffset=0.02,
        xoffset=5,
        decay=1,
        n=None,
        plot=True,
        markers=None,
        genes=None,
        figsize=(6, 3.5),
        markeroffsets=None,
        labelsize=10,
        alpha=1,
):
    if sp.issparse(data):
        zeroRate = 1 - np.squeeze(np.array((data > threshold).mean(axis=0)))
        A = data.multiply(data > threshold)
        A.data = np.log2(A.data)
        meanExpr = np.zeros_like(zeroRate) * np.nan
        detected = zeroRate < 1
        meanExpr[detected] = np.squeeze(np.array(A[:, detected].mean(axis=0))) / (
                1 - zeroRate[detected]
        )
    else:
        zeroRate = 1 - np.mean(data > threshold, axis=0)
        meanExpr = np.zeros_like(zeroRate) * np.nan
        detected = zeroRate < 1
        meanExpr[detected] = np.nanmean(
            np.where(data[:, detected] > threshold, np.log2(data[:, detected]), np.nan),
            axis=0,
        )

    lowDetection = np.array(np.sum(data > threshold, axis=0)).squeeze() < atleast
    # lowDetection = (1 - zeroRate) * data.shape[0] < atleast - .00001
    zeroRate[lowDetection] = np.nan
    meanExpr[lowDetection] = np.nan

    if n is not None:
        up = 10
        low = 0
        for t in range(100):
            nonan = ~np.isnan(zeroRate)
            selected = np.zeros_like(zeroRate).astype(bool)
            selected[nonan] = (
                    zeroRate[nonan] > np.exp(-decay * (meanExpr[nonan] - xoffset)) + yoffset
            )
            if np.sum(selected) == n:
                break
            elif np.sum(selected) < n:
                up = xoffset
                xoffset = (xoffset + low) / 2
            else:
                low = xoffset
                xoffset = (xoffset + up) / 2
        print("Chosen offset: {:.2f}".format(xoffset))
    else:
        nonan = ~np.isnan(zeroRate)
        selected = np.zeros_like(zeroRate).astype(bool)
        selected[nonan] = (
                zeroRate[nonan] > np.exp(-decay * (meanExpr[nonan] - xoffset)) + yoffset
        )

    if plot:
        import matplotlib.pyplot as plt

        if figsize is not None:
            plt.figure(figsize=figsize)
        plt.ylim([0, 1])
        if threshold > 0:
            plt.xlim([np.log2(threshold), np.ceil(np.nanmax(meanExpr))])
        else:
            plt.xlim([0, np.ceil(np.nanmax(meanExpr))])
        x = np.arange(plt.xlim()[0], plt.xlim()[1] + 0.1, 0.1)
        y = np.exp(-decay * (x - xoffset)) + yoffset
        if decay == 1:
            plt.text(
                0.4,
                0.2,
                "{} genes selected\ny = exp(-x+{:.2f})+{:.2f}".format(
                    np.sum(selected), xoffset, yoffset
                ),
                color="k",
                fontsize=labelsize,
                transform=plt.gca().transAxes,
            )
        else:
            plt.text(
                0.4,
                0.2,
                "{} genes selected\ny = exp(-{:.1f}*(x-{:.2f}))+{:.2f}".format(
                    np.sum(selected), decay, xoffset, yoffset
                ),
                color="k",
                fontsize=labelsize,
                transform=plt.gca().transAxes,
            )

        plt.plot(x, y, linewidth=2)
        xy = np.concatenate(
            (
                np.concatenate((x[:, None], y[:, None]), axis=1),
                np.array([[plt.xlim()[1], 1]]),
            )
        )
        t = plt.matplotlib.patches.Polygon(xy, color="r", alpha=0.2)
        plt.gca().add_patch(t)

        plt.scatter(meanExpr, zeroRate, s=3, alpha=alpha, rasterized=True)
        if threshold == 0:
            plt.xlabel("Mean log2 nonzero expression")
            plt.ylabel("Frequency of zero expression")
        else:
            plt.xlabel("Mean log2 nonzero expression")
            plt.ylabel("Frequency of near-zero expression")
        plt.tight_layout()

        if markers is not None and genes is not None:
            if markeroffsets is None:
                markeroffsets = [(0, 0) for g in markers]
            for num, g in enumerate(markers):
                i = np.where(genes == g)[0]
                plt.scatter(meanExpr[i], zeroRate[i], s=10, color="k")
                dx, dy = markeroffsets[num]
                plt.text(
                    meanExpr[i] + dx + 0.1,
                    zeroRate[i] + dy,
                    g,
                    color="k",
                    fontsize=labelsize,
                )

    return selected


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
    import matplotlib
    if ax is None:
        fig, ax = matplotlib.pyplot.subplots(figsize=(8, 8))

    if title is not None:
        ax.set_title(title)

    plot_params = {"alpha": kwargs.get("alpha", 0.6), "s": kwargs.get("s", 10)}

    # Create main plot
    if label_order is not None:
        assert all(np.isin(np.unique(y), label_order))
        classes = [l for l in label_order if l in np.unique(y)]
    else:
        classes = np.unique(y)

    if colors is None:
        default_colors = matplotlib.rcParams["axes.prop_cycle"]
        colors = {k: v["color"] for k, v in zip(classes, default_colors())}

    point_colors = list(map(colors.get, y))
    ax.scatter(x[:, 0], x[:, 1], c=point_colors, rasterized=True, **plot_params)

    # Plot mediods
    if draw_centers:
        centers = []
        for yi in classes:
            mask = yi == y
            centers.append(np.median(x[mask, :2], axis=0))
        centers = np.array(centers)
        center_colors = list(map(colors.get, classes))
        ax.scatter(
            centers[:, 0], centers[:, 1], c=center_colors, s=48, alpha=1, edgecolor="k"
        )

        # Draw mediod labels
        if draw_cluster_labels:
            for idx, label in enumerate(classes):
                ax.text(
                    centers[idx, 0],
                    centers[idx, 1] + 2.2,
                    label,
                    fontsize=kwargs.get("fontsize", 6),
                    horizontalalignment="center",
                )

    # Hide ticks and axis
    ax.set_xticks([]), ax.set_yticks([]), ax.axis("off")

    if draw_legend:
        legend_handles = [
            matplotlib.lines.Line2D(
                [],
                [],
                marker="s",
                color="w",
                markerfacecolor=colors[yi],
                ms=10,
                alpha=1,
                linewidth=0,
                label=yi,
                markeredgecolor="k",
            )
            for yi in classes
        ]
        legend_kwargs_ = dict(loc="upper right", bbox_to_anchor=(1.1, 1.15), frameon=False, )
        if legend_kwargs is not None:
            legend_kwargs_.update(legend_kwargs)
        ax.legend(handles=legend_handles, **legend_kwargs_)
    return fig, ax


def evaluate_embedding(
        embedding, labels, projection_embedding=None, projection_labels=None, sample=None
):
    """Evaluate the embedding using Moran's I index.

    Parameters
    ----------
    embedding: np.ndarray
        The data embedding.
    labels: np.ndarray
        A 1d numpy array containing the labels of each point.
    projection_embedding: Optional[np.ndarray]
        If this is given, the score will relate to how well the projection fits
        the embedding.
    projection_labels: Optional[np.ndarray]
        A 1d numpy array containing the labels of each projection point.
    sample: Optional[int]
        If this is specified, the score will be computed on a sample of points.

    Returns
    -------
    float
        Moran's I index.

    """
    has_projection = projection_embedding is not None
    if projection_embedding is None:
        projection_embedding = embedding
        if projection_labels is not None:
            raise ValueError(
                "If `projection_embedding` is None then `projection_labels make no sense`"
            )
        projection_labels = labels

    if embedding.shape[0] != labels.shape[0]:
        raise ValueError("The shape of the embedding and labels don't match")

    if projection_embedding.shape[0] != projection_labels.shape[0]:
        raise ValueError("The shape of the reference embedding and labels don't match")

    if sample is not None:
        n_samples = embedding.shape[0]
        sample_indices = np.random.choice(
            n_samples, size=min(sample, n_samples), replace=False
        )
        embedding = embedding[sample_indices]
        labels = labels[sample_indices]

        n_samples = projection_embedding.shape[0]
        sample_indices = np.random.choice(
            n_samples, size=min(sample, n_samples), replace=False
        )
        projection_embedding = projection_embedding[sample_indices]
        projection_labels = projection_labels[sample_indices]

    weights = projection_labels[:, None] == labels
    if not has_projection:
        np.fill_diagonal(weights, 0)

    mu = np.asarray(embedding.mean(axis=0)).ravel()

    numerator = np.sum(weights * ((projection_embedding - mu) @ (embedding - mu).T))
    denominator = np.sum((projection_embedding - mu) ** 2)

    return projection_embedding.shape[0] / np.sum(weights) * numerator / denominator


def embedding_tsne(x: List[np.ndarray]):
    x = np.stack(x)
    tsne = TSNE(
        perplexity=30,
        metric="euclidean",
        n_jobs=16,
        random_state=42,
        verbose=True,
    )

    embedding_xxx = tsne.fit(x)
    return embedding_xxx


def plot_tsne(x, y):
    fig, ax = plt.subplots(figsize=(8, 8))
    fig, ax = plot(x=x, y=y, alpha=0.75, ax=ax, fig=fig)
    return fig, ax


def visualize_expert_choice(expert_index, input_sample_RGB, input_sample_IR, input_sample_DEPTH,expert_num=16):
    fig_RGB = []
    fig_IR = []
    fig_DEPTH = []
    batch_size, layers, modalities, tokens = expert_index.shape
    patch_width = 224 // 14
    colormap = plt.get_cmap('hsv')
    for b in range(batch_size):
        for m in range(modalities):
            expert_per_modality = expert_index[b, -1, m].view(14, 14).cpu().numpy()
            input_modality_image = None
            if m == 0:
                input_modality_image = input_sample_RGB[b].cpu().numpy()
            if m == 1:
                input_modality_image = input_sample_IR[b].cpu().numpy()
            if m == 2:
                input_modality_image = input_sample_DEPTH[b].cpu().numpy()

            input_modality_image = np.transpose(input_modality_image, (1, 2, 0))
            fig, ax = plt.subplots(figsize=(14, 14))
            ax.imshow(input_modality_image)

            for i in range(14):
                for j in range(14):
                    expert_id = int(expert_per_modality[i, j])
                    color = colormap(expert_id*1.0/expert_num)

                    x0 = j * patch_width
                    y0 = i * patch_width
                    x1 = x0 + patch_width
                    y1 = y0 + patch_width

                    fig.gca().add_patch(Rectangle((x0, y0), patch_width, patch_width,
                                                  facecolor=color, edgecolor=color, alpha=0.7))

                    x = j * patch_width + patch_width // 2
                    y = i * patch_width + patch_width // 2

                    # 绘制文本
                    ax.text(x, y, str(expert_per_modality[i, j]),
                             # color='white' if expert_per_modality[i, j] % 2 == 0 else 'black',
                             color=color,
                             fontsize=9, ha='center', va='center')

            ax.axis('off')  # 关闭坐标轴
            ax.set_title(f'Batch {b}, Modality {m}')
            if m == 0:
                fig_RGB.append(fig)
            if m == 1:
                fig_IR.append(fig)
            if m == 2:
                fig_DEPTH.append(fig)
    return fig_RGB, fig_IR, fig_DEPTH

