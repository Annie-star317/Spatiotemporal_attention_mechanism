import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import json
import os
from pathlib import Path


OUTPUT_DIR = Path(__file__).resolve().parent / "image" / "heatmaps_unified_scale"


def _coerce_numeric_dataframe(df):
    """把百分比字符串等表格值转换成可用于热力图的数值。"""
    numeric_df = df.copy()
    for col in numeric_df.columns:
        numeric_df[col] = (
            numeric_df[col]
            .astype(str)
            .str.replace('%', '', regex=False)
            .str.strip()
            .replace({'': np.nan, 'nan': np.nan})
        )
        numeric_df[col] = pd.to_numeric(numeric_df[col], errors='coerce')
    return numeric_df


def _format_percent_annotations(df):
    formatter = lambda x: '' if pd.isna(x) else f'{x:g}%'
    if hasattr(df, 'map'):
        return df.map(formatter)
    return df.applymap(formatter)


def _configure_font():
    plt.rcParams['font.sans-serif'] = [
        'Arial',
        'DejaVu Sans',
    ]
    plt.rcParams['axes.unicode_minus'] = False


def plot_heatmap(
    data,
    row_labels=None,
    col_labels=None,
    cmap='viridis',
    vmin=None,
    vmax=None,
    figsize=(10, 8),
    cbar_kws=None,
    annot=False,
    fmt='.2f',
    linewidths=0.5,
    linecolor='white',
    title=None,
    xlabel=None,
    ylabel=None,
    output_file=None
):
    """
    绘制热力图，支持多种数据来源和丰富的自定义选项。

    参数
    ----------
    data : str 或 pd.DataFrame
        数据来源。可以是文件路径（.csv, .xlsx, .json）或 Pandas DataFrame。
        如果文件为 JSON，需为二维数组或带有行列索引的字典结构。
    row_labels : list, optional
        行标签列表，长度需与数据行数一致。
    col_labels : list, optional
        列标签列表，长度需与数据列数一致。
    cmap : str or matplotlib colormap, default='viridis'
        颜色映射，例如 'coolwarm', 'RdBu_r', 'YlOrRd' 等。
    vmin, vmax : float, optional
        颜色区间的下限和上限。若不指定则自动根据数据计算。
    figsize : tuple, default=(10, 8)
        图形尺寸 (宽度, 高度)，单位为英寸。
    cbar_kws : dict, optional
        传递给 seaborn.heatmap 的 colorbar 关键字参数，用于定制图例。
        例如：{'label': 'Values', 'shrink': 0.8, 'aspect': 30}。
    annot : bool, default=False
        是否在每个单元格中显示数值。
    fmt : str, default='.2f'
        注释数值的格式，如 '.1f' 表示保留一位小数。
    linewidths : float, default=0.5
        单元格之间的分割线宽度。
    linecolor : str, default='white'
        分割线颜色。
    title : str, optional
        图表标题。
    xlabel, ylabel : str, optional
        X轴和Y轴标签。
    output_file : str, optional
        若提供，则将图形保存到该路径（支持 .png, .pdf, .svg 等）。

    返回
    -------
    fig, ax : matplotlib.figure.Figure, matplotlib.axes.Axes
        图形和坐标轴对象，可用于进一步定制。
    """
    # -------------------- 1. 加载数据 --------------------
    if isinstance(data, pd.DataFrame):
        df = data.copy()
    elif isinstance(data, str):
        ext = Path(data).suffix.lower()
        if ext == '.csv':
            df = pd.read_csv(data, index_col=0)  # 假设第一列为行索引
            # 若没有行索引，则重置
            if df.index.name is None and df.index[0] is not None:
                # 如果读取后索引是数字，说明第一列不是索引，则重新读取不带 index_col
                df = pd.read_csv(data)
        elif ext in ['.xls', '.xlsx']:
            df = pd.read_excel(data, index_col=0)
            if df.index.name is None and df.index[0] is not None:
                df = pd.read_excel(data)
        elif ext == '.json':
            with open(data, 'r') as f:
                raw = json.load(f)
            # 尝试转换为 DataFrame
            if isinstance(raw, list):
                # 假设是二维列表，或者列表字典
                df = pd.DataFrame(raw)
            elif isinstance(raw, dict):
                # 尝试构造 DataFrame
                df = pd.DataFrame(raw)
            else:
                raise ValueError("JSON 格式不支持，请使用二维数组或字典结构。")
        else:
            raise ValueError(f"不支持的文件格式: {ext}，请使用 .csv, .xlsx, .json")
    else:
        raise TypeError("data 必须为文件路径 (str) 或 pandas DataFrame")

    # 如果数据为纯数值矩阵，但无行列标签，使用自定义标签
    if row_labels is not None:
        if len(row_labels) != df.shape[0]:
            raise ValueError(f"row_labels 长度 ({len(row_labels)}) 与数据行数 ({df.shape[0]}) 不匹配")
        df.index = row_labels
    if col_labels is not None:
        if len(col_labels) != df.shape[1]:
            raise ValueError(f"col_labels 长度 ({len(col_labels)}) 与数据列数 ({df.shape[1]}) 不匹配")
        df.columns = col_labels

    df = _coerce_numeric_dataframe(df)

    if df.isna().all().all():
        raise ValueError("The heatmap data does not contain any numeric values.")

    # -------------------- 2. 绘制热力图 --------------------
    # 设置颜色区间
    if vmin is None:
        vmin = np.nanmin(df.values)
    if vmax is None:
        vmax = np.nanmax(df.values)

    # 默认 colorbar 设置
    if cbar_kws is None:
        cbar_kws = {}
    # 确保图例有标签（如果没有指定 label）
    if 'label' not in cbar_kws:
        cbar_kws['label'] = 'Value'

    # 创建图形
    fig, ax = plt.subplots(figsize=figsize)

    # 调用 seaborn heatmap
    sns.heatmap(
        df,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        annot=annot,
        fmt=fmt,
        linewidths=linewidths,
        linecolor=linecolor,
        cbar_kws=cbar_kws,
        ax=ax
    )

    # 设置标题和轴标签
    if title:
        ax.set_title(title)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)

    # 调整布局
    plt.tight_layout()

    # 保存
    if output_file:
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"Figure saved to: {output_file}")

    return fig, ax


def build_heatmap_data():
    """Heatmap data for replacement and feature-fusion experiments."""
    return [
        {
            'title': 'Image Spatial FC Replacement',
            'file': '01_image_space_fc_replacement.png',
            'data': pd.DataFrame(
                [[0.0, -89.0], [-15.0, -31.25]],
                index=['Graph Spatial Attention', 'Graph Spatial FC'],
                columns=['Image Spatial Attention', 'Image Spatial FC'],
            ),
            'figsize': (7, 5),
        },
        {
            'title': 'Image Temporal FC Replacement',
            'file': '02_image_temporal_fc_replacement.png',
            'data': pd.DataFrame(
                [[0.0, -17.0], [-97.0, -14.0]],
                index=['Graph Temporal Attention', 'Graph Temporal FC'],
                columns=['Image Temporal Attention', 'Image Temporal FC'],
            ),
            'figsize': (7, 5),
        },
        {
            'title': 'Spatiotemporal FC Replacement',
            'file': '03_spatiotemporal_fc_replacement.png',
            'data': pd.DataFrame(
                [[0.0, -31.25], [-14.0, -12.5]],
                index=['Temporal Attention', 'Temporal FC'],
                columns=['Spatial Attention', 'Spatial FC'],
            ),
            'figsize': (7, 5),
        },
        {
            'title': 'Image Spatial CNN/GNN Replacement',
            'file': '04_image_space_cnn_gnn_replacement.png',
            'data': pd.DataFrame(
                [[0.0, -10.5], [-8.75, -9.0]],
                index=['Graph Spatial Attention', 'Graph Spatial GNN'],
                columns=['Image Spatial Attention', 'Image Spatial CNN'],
            ),
            'figsize': (7, 5),
        },
        {
            'title': 'Image Temporal RNN Replacement',
            'file': '05_image_temporal_rnn_replacement.png',
            'data': pd.DataFrame(
                [[0.0, -11.75], [-15.25, -6.75]],
                index=['Graph Temporal Attention', 'Graph Temporal RNN'],
                columns=['Image Temporal Attention', 'Image Temporal RNN'],
            ),
            'figsize': (7, 5),
        },
        {
            'title': 'Spatiotemporal CNN/RNN Replacement',
            'file': '06_spatiotemporal_cnn_rnn_replacement.png',
            'data': pd.DataFrame(
                [[0.0, -9.0], [-6.75, -8.5]],
                index=['Temporal Attention', 'Temporal RNN'],
                columns=['Spatial Attention', 'Spatial CNN'],
            ),
            'figsize': (7, 5),
        },
        {
            'title': 'Feature Fusion: Concatenation Comparison',
            'file': '07_feature_fusion_concat.png',
            'data': pd.DataFrame(
                [[0.0, -5.25, -21.25, -54.5], [-7.25, -21.25, -23.25, -56.0]],
                index=['ST Cross-Attention', 'ST Concatenation'],
                columns=[
                    'Spatial Cross-Attn\n+ Temporal Cross-Attn',
                    'Spatial Cross-Attn\n+ Temporal Concat',
                    'Spatial Concat\n+ Temporal Cross-Attn',
                    'Spatial Concat\n+ Temporal Concat',
                ],
            ),
            'figsize': (12, 5),
        },
        {
            'title': 'Feature Fusion: LMF Comparison',
            'file': '08_feature_fusion_lmf.png',
            'data': pd.DataFrame(
                [[0.0, -12.75, -17.25, -12.25], [-4.0, -23.5, -21.0, -8.0]],
                index=['ST Cross-Attention', 'ST LMF'],
                columns=[
                    'Spatial Cross-Attn\n+ Temporal Cross-Attn',
                    'Spatial Cross-Attn\n+ Temporal LMF',
                    'Spatial LMF\n+ Temporal Cross-Attn',
                    'Spatial LMF\n+ Temporal LMF',
                ],
            ),
            'figsize': (12, 5),
        },
    ]


def generate_all_heatmaps(output_dir=OUTPUT_DIR):
    _configure_font()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    saved_files = []
    for item in build_heatmap_data():
        df = item['data']
        output_file = output_dir / item['file']
        fig, ax = plot_heatmap(
            data=df,
            cmap='RdYlGn',
            vmin=-100,
            vmax=0,
            figsize=item['figsize'],
            cbar_kws={'label': 'Relative Change (%)', 'shrink': 0.85},
            annot=_format_percent_annotations(df),
            fmt='',
            linewidths=1,
            linecolor='white',
            title=item['title'],
            xlabel='Compared Method',
            ylabel='Baseline Method',
            output_file=output_file,
        )
        ax.tick_params(axis='x', labelrotation=0)
        ax.tick_params(axis='y', labelrotation=0)
        fig.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close(fig)
        saved_files.append(output_file)

    return saved_files


if __name__ == '__main__':
    files = generate_all_heatmaps()
    print('Generated heatmaps:')
    for file in files:
        print(file)
