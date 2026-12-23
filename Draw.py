import json
import os
import textwrap
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.colors as mcolors
from collections import OrderedDict

try:
    import pandas as pd
except ImportError:
    pd = None

try:
    from scipy.signal import savgol_filter
except ImportError:
    savgol_filter = None

SCHEME_NAMES_ZH = {
    'ColorBrewer Set1': 'ColorBrewer 闆嗗悎1',
    'ColorBrewer Set2': 'ColorBrewer 闆嗗悎2',
    'ColorBrewer Set3': 'ColorBrewer 闆嗗悎3',
    'ColorBrewer Dark2': 'ColorBrewer 娣辫壊2',
    'ColorBrewer Paired': 'ColorBrewer 閰嶅',
    'Tableau 10': 'Tableau 10',
    'Tableau 20': 'Tableau 20',
    'Okabe-Ito (Colorblind)': 'Okabe-Ito (鑹茬洸鍙嬪ソ)',
    'Wong (Colorblind)': 'Wong (鑹茬洸鍙嬪ソ)',
    'Tol Bright': 'Tol 鏄庝寒',
    'Tol Vibrant': 'Tol 椴滆壋',
    'Nature Style': 'Nature 椋庢牸',
    'Science Style': 'Science 椋庢牸',
    'IEEE Standard': 'IEEE 鏍囧噯',
    'Matplotlib Default': 'Matplotlib 榛樿',
    'Seaborn Deep': 'Seaborn 娣辫壊',
    'Seaborn Colorblind': 'Seaborn 鑹茬洸鍙嬪ソ',
    'Viridis': 'Viridis',
    'Plasma': 'Plasma',
    'Inferno': 'Inferno',
    'Magma': 'Magma',
    'Cividis': 'Cividis'
}

SCHEME_NAMES_REVERSE = {value: key for key, value in SCHEME_NAMES_ZH.items()}

COLOR_SCHEMES = {
    'ColorBrewer Set1': ['#e41a1c', '#377eb8', '#4daf4a', '#984ea3', '#ff7f00', '#ffff33', '#a65628', '#f781bf', '#999999', '#66c2a5', '#fc8d62', '#8da0cb'],
    'ColorBrewer Set2': ['#66c2a5', '#fc8d62', '#8da0cb', '#e78ac3', '#a6d854', '#ffd92f', '#e5c494', '#b3b3b3', '#8dd3c7', '#ffffb3', '#bebada', '#fb8072'],
    'ColorBrewer Set3': ['#8dd3c7', '#ffffb3', '#bebada', '#fb8072', '#80b1d3', '#fdb462', '#b3de69', '#fccde5', '#d9d9d9', '#bc80bd', '#ccebc5', '#ffed6f'],
    'ColorBrewer Dark2': ['#1b9e77', '#d95f02', '#7570b3', '#e7298a', '#66a61e', '#e6ab02', '#a6761d', '#666666', '#1f78b4', '#33a02c', '#fb9a99', '#fdbf6f'],
    'ColorBrewer Paired': ['#a6cee3', '#1f78b4', '#b2df8a', '#33a02c', '#fb9a99', '#e31a1c', '#fdbf6f', '#ff7f00', '#cab2d6', '#6a3d9a', '#ffff99', '#b15928'],
    'Tableau 10': ['#4e79a7', '#f28e2c', '#e15759', '#76b7b2', '#59a14f', '#edc949', '#af7aa1', '#ff9da7', '#9c755f', '#bab0ab'],
    'Tableau 20': ['#4e79a7', '#f28e2c', '#e15759', '#76b7b2', '#59a14f', '#edc949', '#af7aa1', '#ff9da7', '#9c755f', '#bab0ab', '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf'],
    'Okabe-Ito (Colorblind)': ['#000000', '#e69f00', '#56b4e9', '#009e73', '#f0e442', '#0072b2', '#d55e00', '#cc79a7', '#999999', '#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6', '#1abc9c'],
    'Wong (Colorblind)': ['#000000', '#e69f00', '#56b4e9', '#009e73', '#f0e442', '#0072b2', '#d55e00', '#cc79a7', '#cccccc', '#882255', '#332288', '#117733', '#44aa99', '#999933', '#aa4499'],
    'Tol Bright': ['#4477aa', '#ee6677', '#228833', '#ccbb44', '#66ccee', '#aa3377', '#bbbbbb', '#ee7733', '#009988', '#eecc66', '#994455', '#997700', '#999999'],
    'Tol Vibrant': ['#0077bb', '#33bbee', '#009988', '#ee7733', '#cc3311', '#ee3377', '#bbbbbb', '#332288', '#88ccee', '#44aa99', '#117733', '#999933', '#ddcc77'],
    'Nature Style': ['#0072b2', '#d55e00', '#009e73', '#cc79a7', '#f0e442', '#56b4e9', '#e69f00', '#000000', '#52854c', '#ffdb6d', '#d16103', '#c4961a', '#293352'],
    'Science Style': ['#3b4992', '#ee0000', '#008b45', '#631879', '#008280', '#bb0021', '#5f559b', '#a20056', '#808180', '#1b1919', '#0f8b8d', '#91d1c2', '#f39b7f'],
    'IEEE Standard': ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf', '#aec7e8', '#ffbb78', '#98df8a', '#ff9896', '#c5b0d5'],
    'Matplotlib Default': ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf', '#aec7e8', '#ffbb78', '#98df8a', '#ff9896', '#c5b0d5'],
    'Seaborn Deep': ['#4c72b0', '#dd8452', '#55a868', '#c44e52', '#8172b3', '#937860', '#da8bc3', '#8c8c8c', '#ccb974', '#64b5cd', '#8dd3c7', '#ccb974', '#e1c72b', '#7f7f7f', '#e377c2'],
    'Seaborn Colorblind': ['#0072b2', '#e69f00', '#009e73', '#cc79a7', '#56b4e9', '#f0e442', '#d55e00', '#000000', '#882255', '#332288', '#117733', '#44aa99', '#999933', '#aa4499', '#ddcc77'],
    'Viridis': ['#440154', '#472d7b', '#3b528b', '#2c728e', '#21918c', '#27ae80', '#5ec962', '#a0da39', '#fde725', '#f0f921', '#e6e600', '#ffff88', '#ffea00', '#ffb000', '#ff6b00'],
    'Plasma': ['#0d0887', '#46039f', '#7201a8', '#9c179e', '#bd3786', '#d8576b', '#ed7953', '#fb9f3a', '#fdca26', '#f0f921', '#ffff88', '#ffe617', '#ffcc00', '#ffa500', '#ff6b00'],
    'Inferno': ['#000004', '#1b0c41', '#4a0c6b', '#781c6d', '#a52c60', '#cf4446', '#ed6925', '#fb9b06', '#f7d13d', '#fcffa4', '#ffff88', '#ffe617', '#ffcc00', '#ffa500', '#ff6b00'],
    'Magma': ['#000004', '#180f3d', '#440f76', '#721f81', '#9e2f7f', '#cd4071', '#f1605d', '#fd9567', '#fec98d', '#fcfebf', '#ffff88', '#ffe617', '#ffcc00', '#ffa500', '#ff6b00'],
    'Cividis': ['#00204d', '#00336e', '#1d4e89', '#3d679e', '#5a7fb0', '#7b9bc4', '#9fb7d7', '#c4d2e9', '#e8e8e8', '#f1e8c6', '#f9e1a1', '#fcd678', '#fac228', '#f5a000', '#e67e00']
}

class ColorPickerDialog:
    """Doc."""
    def __init__(self, parent, current_color, color_schemes):
        self.scheme_names_zh = SCHEME_NAMES_ZH
        self.scheme_names_reverse = SCHEME_NAMES_REVERSE
        self.parent = parent
        self.current_color = current_color
        self.color_schemes = color_schemes
        self.selected_color = current_color
        self.selected_scheme = None

        self.dialog = tk.Toplevel(parent)
        self.dialog.title("Select Research Color Scheme")
        self.dialog.geometry("550x500")
        self.dialog.resizable(False, False)
        self.dialog.transient(parent)
        self.dialog.grab_set()

        self.create_widgets()

    def create_widgets(self):
        # 涓绘鏋?
        main_frame = ttk.Frame(self.dialog, padding=10)
        main_frame.pack(fill=tk.BOTH, expand=True)

        # 閰嶈壊鏂规閫夋嫨
        ttk.Label(main_frame, text="Color Scheme:").pack(anchor=tk.W, pady=(0,5))

        self.scheme_var = tk.StringVar()
        # 榛樿閫変腑绗竴涓厤鑹叉柟妗?
        first_scheme_zh = list(self.scheme_names_zh.values())[0]
        self.scheme_var.set(first_scheme_zh)

        self.scheme_combo = ttk.Combobox(
            main_frame,
            textvariable=self.scheme_var,
            values=list(self.scheme_names_zh.values()),
            state='readonly'
        )
        self.scheme_combo.pack(fill=tk.X, pady=(0,10))
        self.scheme_combo.bind('<<ComboboxSelected>>', self.on_scheme_selected)

        # 棰滆壊棰勮鍖哄煙
        ttk.Label(main_frame, text="Color Preview:").pack(anchor=tk.W, pady=(0,5))

        # 鍒涘缓甯︽粴鍔ㄦ潯鐨勬鏋?
        self.color_canvas_frame = ttk.Frame(main_frame)
        self.color_canvas_frame.pack(fill=tk.BOTH, expand=True, pady=(0,10))

        # 鍒涘缓鐢诲竷鍜屾粴鍔ㄦ潯
        self.color_canvas = tk.Canvas(self.color_canvas_frame, height=200, width=280)
        self.color_scrollbar = ttk.Scrollbar(self.color_canvas_frame, orient=tk.VERTICAL, command=self.color_canvas.yview)
        self.color_canvas.configure(yscrollcommand=self.color_scrollbar.set)

        # 鏀剧疆鐢诲竷鍜屾粴鍔ㄦ潯
        self.color_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.color_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # 鍒涘缓棰滆壊鎸夐挳鐨勫鍣ㄦ鏋?
        self.color_frame = ttk.Frame(self.color_canvas)
        self.color_canvas.create_window((0, 0), window=self.color_frame, anchor=tk.NW)

        # 缁戝畾榧犳爣婊氳疆浜嬩欢
        self.color_canvas.bind('<Configure>', self.on_canvas_configure)
        self.color_canvas.bind_all('<MouseWheel>', self.on_mousewheel)

        self.color_buttons = []
        self.create_color_buttons()

        # 褰撳墠閫夋嫨鏄剧ず
        current_frame = ttk.Frame(main_frame)
        current_frame.pack(fill=tk.X, pady=(10,0))

        ttk.Label(current_frame, text="Current Selection:").pack(side=tk.LEFT)
        self.current_label = ttk.Label(current_frame, text="", foreground=self.current_color)
        self.current_label.pack(side=tk.LEFT, padx=(10,0))

        # 鑷畾涔夐鑹茶緭鍏?
        custom_frame = ttk.Frame(main_frame)
        custom_frame.pack(fill=tk.X, pady=(10,0))

        ttk.Label(custom_frame, text="鑷畾涔夐鑹?(鍗佸叚杩涘埗):").pack(side=tk.LEFT)
        self.custom_color_var = tk.StringVar()
        self.custom_color_entry = ttk.Entry(custom_frame, textvariable=self.custom_color_var, width=10)
        self.custom_color_entry.pack(side=tk.LEFT, padx=(5,0))
        # 璁剧疆鍗犱綅绗︽枃鏈紝鎻愮ず鐢ㄦ埛杈撳叆鏍煎紡
        self.custom_color_entry.insert(0, "#000000")
        self.custom_color_entry.config(foreground='gray')

        # 缁戝畾浜嬩欢锛屽綋鐢ㄦ埛寮€濮嬭緭鍏ユ椂娓呴櫎鍗犱綅绗?
        def on_entry_focus(event):
            if self.custom_color_entry.get() == "#000000":
                self.custom_color_entry.delete(0, tk.END)
                self.custom_color_entry.config(foreground='black')

        def on_entry_focusout(event):
            if not self.custom_color_entry.get():
                self.custom_color_entry.insert(0, "#000000")
                self.custom_color_entry.config(foreground='gray')

        self.custom_color_entry.bind('<FocusIn>', on_entry_focus)
        self.custom_color_entry.bind('<FocusOut>', on_entry_focusout)

        ttk.Button(custom_frame, text="Apply Custom", command=self.apply_custom_color).pack(side=tk.LEFT, padx=(5,0))

        # 鎸夐挳鍖哄煙
        btn_frame = ttk.Frame(main_frame)
        btn_frame.pack(fill=tk.X, pady=(20,0))

        ttk.Button(btn_frame, text="OK", command=self.on_ok).pack(side=tk.RIGHT, padx=(5,0))
        ttk.Button(btn_frame, text="Cancel", command=self.on_cancel).pack(side=tk.RIGHT)

    def create_color_buttons(self):
        """Doc."""
        # 娓呴櫎涔嬪墠鐨勬寜閽拰琛屽鍣紝闃叉娈嬬暀鐨勭┖鐧借
        for btn in self.color_buttons:
            try:
                btn.destroy()
            except Exception:
                pass
        self.color_buttons.clear()
        for child in self.color_frame.winfo_children():
            try:
                child.destroy()
            except Exception:
                pass

        # 鑾峰彇褰撳墠閫変腑鐨勯厤鑹叉柟妗堢殑棰滆壊鍒楄〃
        selected_scheme_zh = self.scheme_var.get()
        if selected_scheme_zh:
            selected_scheme_en = self.scheme_names_reverse.get(selected_scheme_zh, selected_scheme_zh)
            colors = self.color_schemes.get(selected_scheme_en, [])
        else:
            # 濡傛灉娌℃湁閫変腑鏂规锛岄粯璁や娇鐢ㄧ涓€涓柟妗?
            first_scheme = list(self.color_schemes.keys())[0]
            colors = self.color_schemes.get(first_scheme, [])

        # 鏍规嵁棰滆壊鏁伴噺鍔ㄦ€佽皟鏁寸綉鏍煎竷灞€
        if len(colors) <= 9:
            # 3x3缃戞牸
            rows, cols = 3, 3
        elif len(colors) <= 12:
            # 4x3缃戞牸
            rows, cols = 4, 3
        elif len(colors) <= 15:
            # 5x3缃戞牸
            rows, cols = 5, 3
        else:
            # 6x3缃戞牸锛岃秴杩?5涓鑹叉椂浣跨敤6x3甯冨眬
            rows, cols = 6, 3

        # 鍒涘缓缃戞牸
        for i in range(rows):
            row_frame = ttk.Frame(self.color_frame)
            row_frame.pack(fill=tk.X, pady=1, anchor=tk.W)  # 纭繚宸﹀榻?

            for j in range(cols):
                idx = i * cols + j
                if idx < len(colors):
                    color = colors[idx]
                    btn = tk.Button(
                        row_frame,
                        bg=color,
                        text="",  # 涓嶆樉绀烘枃瀛楋紝鍙樉绀洪鑹?
                        width=8,  # 绋嶅井缂╁皬瀹藉害
                        height=2,
                        relief=tk.RAISED,
                        command=lambda c=color: self.select_color(c)
                    )
                    btn.pack(side=tk.LEFT, padx=1, pady=1)
                    self.color_buttons.append(btn)

        # 鏇存柊鐢诲竷婊氬姩鍖哄煙锛氫娇鐢ㄥ鍣ㄧ殑璇锋眰灏哄锛坵info_reqwidth/height锛夋潵閬垮厤绌虹櫧
        self.color_frame.update_idletasks()

        try:
            req_w = self.color_frame.winfo_reqwidth()
            req_h = self.color_frame.winfo_reqheight()
            # 璁剧疆婊氬姩鍖哄煙骞跺畾浣嶅埌椤堕儴锛屾坊鍔犲皯閲忚竟璺?
            self.color_canvas.configure(scrollregion=(0, 0, req_w + 10, req_h + 10))

            # 寤惰繜澶氭灏嗚鍥剧Щ鍔ㄥ埌椤堕儴锛岀‘淇濅笉鍚屽钩鍙?涓婚涓嬮兘鐢熸晥
            def _reset_view():
                try:
                    self.color_canvas.yview_moveto(0.0)
                    self.color_canvas.xview_moveto(0.0)
                    # 鍚屾鏇存柊灏忛儴浠跺竷灞€
                    self.color_canvas.update_idletasks()
                except Exception:
                    pass

            # 澶氶樁娈靛浣嶏細鐭欢杩熶笌杈冨ぇ寤惰繜涓€璧蜂娇鐢紝澧炲己鍙潬鎬?
            self.color_canvas.after(10, _reset_view)
            self.color_canvas.after(80, _reset_view)
            self.color_canvas.after(200, _reset_view)
        except Exception:
            # 鍏滃簳榛樿鍊?
            self.color_canvas.configure(scrollregion=(0, 0, 280, 200))
            self.color_canvas.after(50, lambda: (self.color_canvas.yview_moveto(0.0), self.color_canvas.xview_moveto(0.0)))

    def on_scheme_selected(self, event):
        """Doc."""
        chinese_name = self.scheme_var.get()
        self.selected_scheme = self.scheme_names_reverse.get(chinese_name, chinese_name)
        self.create_color_buttons()
        # 鍐嶆瑙﹀彂澶嶄綅锛岄槻姝㈠湪鏌愪簺绯荤粺/涓婚涓嬫粴鍔ㄦ潯浣嶇疆鏈浣嶇殑闂
        try:
            self.color_canvas.after(10, lambda: (self.color_canvas.yview_moveto(0.0), self.color_canvas.xview_moveto(0.0)))
            self.color_canvas.after(100, lambda: (self.color_canvas.yview_moveto(0.0), self.color_canvas.xview_moveto(0.0)))
        except Exception:
            pass

    def select_color(self, color):
        """Doc."""
        self.selected_color = color
        self.current_label.config(text=color, foreground=color)

        # 楂樹寒鏄剧ず閫変腑鐨勯鑹?
        for btn in self.color_buttons:
            if btn.cget('bg') == color:
                btn.config(relief=tk.SUNKEN)
            else:
                btn.config(relief=tk.RAISED)

    def on_canvas_configure(self, event):
        """Doc."""
        self.color_canvas.configure(scrollregion=self.color_canvas.bbox('all'))

    def on_mousewheel(self, event):
        """Doc."""
        self.color_canvas.yview_scroll(int(-1*(event.delta/120)), 'units')

    def apply_custom_color(self):
        """Doc."""
        custom_color = self.custom_color_var.get().strip()

        # 濡傛灉杈撳叆鐨勬槸鍗犱綅绗︽枃鏈紝蹇界暐
        if custom_color == "#000000" and self.custom_color_entry.cget('foreground') == 'gray':
            messagebox.showwarning("杈撳叆鎻愮ず", "璇疯緭鍏ヤ竴涓崄鍏繘鍒堕鑹蹭唬鐮侊紝渚嬪 #FF0000")
            return

        # 绉婚櫎鎵€鏈夌┖鏍煎拰鍙兘鐨勯澶栧瓧绗?
        custom_color = custom_color.replace(' ', '').upper()

        # 濡傛灉娌℃湁#鍙凤紝娣诲姞瀹?
        if not custom_color.startswith('#'):
            custom_color = '#' + custom_color

        # 楠岃瘉棰滆壊鏍煎紡
        if len(custom_color) == 7:
            # 妫€鏌ユ槸鍚﹀彧鍖呭惈鏈夋晥鐨勫崄鍏繘鍒跺瓧绗?
            hex_part = custom_color[1:]
            valid_chars = '0123456789ABCDEF'

            if all(c in valid_chars for c in hex_part):
                try:
                    # 娴嬭瘯棰滆壊鏄惁鏈夋晥
                    self.color_canvas.create_rectangle(0, 0, 1, 1, fill=custom_color)
                    self.select_color(custom_color)
                    return  # 鎴愬姛搴旂敤棰滆壊
                except tk.TclError:
                    pass  # 棰滆壊鏃犳晥锛岀户缁埌閿欒鎻愮ず

        # 濡傛灉鍒拌揪杩欓噷锛岃鏄庤緭鍏ユ棤鏁?
        messagebox.showerror("鏃犳晥棰滆壊", "璇疯緭鍏ユ湁鏁堢殑鍗佸叚杩涘埗棰滆壊浠ｇ爜銆俓n\n鏍煎紡锛? + 6浣嶅崄鍏繘鍒舵暟瀛梊n绀轰緥锛?FF0000 (绾㈣壊)銆?00FF00 (缁胯壊)銆?0000FF (钃濊壊)")

    def on_ok(self):
        """Doc."""
        self.dialog.destroy()

    def on_cancel(self):
        """Doc."""
        self.selected_color = self.current_color
        self.dialog.destroy()

    def show(self):
        """Doc."""
        self.dialog.wait_window()
        return self.selected_color, self.selected_scheme

class MultiCurveChartApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Multi-Curve Data Visualization Tool")
        
        # 瀛樺偍澶氫釜鏂囦欢鐨勬暟鎹?
        self.file_data = OrderedDict()  # 鏂囦欢鍚?-> 鏁版嵁瀛楀吀
        self.file_labels = {}  # 鏂囦欢鍚?-> 鑷畾涔夋爣绛?                                               
        self.file_colors = {}  # 鏂囦欢鍚?-> 棰滆壊
        self.file_enabled = {}
        
        self.color_schemes = COLOR_SCHEMES

        # 榛樿閰嶈壊鏂规
        self.current_scheme = 'Tableau 20'
        self.available_colors = self.color_schemes[self.current_scheme].copy()
        self.color_index = 0
        
        # 鍒濆鍖栨墍鏈塗kinter鍙橀噺
        self.smooth_enabled = tk.BooleanVar(value=False)
        self.mean_shadow_enabled = tk.BooleanVar(value=True)
        self.window_length = tk.IntVar(value=5)
        self.polyorder = tk.IntVar(value=2)
        self.mean_shadow_window = tk.IntVar(value=25)
        self.figure_width = tk.DoubleVar(value=12.0)
        self.figure_height = tk.DoubleVar(value=8.0)
        self.last_data_dir = os.getcwd()
        self.last_save_dir = os.getcwd()

        self.scheme_names_zh = SCHEME_NAMES_ZH
        self.scheme_names_reverse = SCHEME_NAMES_REVERSE
        
        # 鍒濆鍖栫晫闈㈢粍浠?
        self.create_widgets()
        self.init_chart()
        
    def create_widgets(self):
        # 鍒涘缓鎺у埗闈㈡澘
        control_frame = ttk.Frame(self.root, padding=10)
        control_frame.pack(side=tk.TOP, fill=tk.X)
        
        # 鏂囦欢鎿嶄綔鍖哄煙
        file_frame = ttk.LabelFrame(control_frame, text="File Management", padding=5)
        file_frame.pack(side=tk.LEFT, padx=5, fill=tk.Y)
        
        ttk.Button(
            file_frame,
            text="Add Data Files",
            command=self.add_multiple_files  # 鏀寔澶氭枃浠堕€夋嫨
        ).pack(side=tk.LEFT, padx=2)
        
        ttk.Button(
            file_frame,
            text="Clear All Files",
            command=self.clear_all_files
        ).pack(side=tk.LEFT, padx=2)
        
        # 鍧愭爣杞撮€夋嫨缁勪欢
        axis_frame = ttk.Frame(control_frame)
        axis_frame.pack(side=tk.LEFT, padx=10)
        
        ttk.Label(axis_frame, text="X Axis Field:").pack(side=tk.LEFT, padx=2)
        self.x_axis_combobox = ttk.Combobox(axis_frame, width=15)
        self.x_axis_combobox.pack(side=tk.LEFT, padx=2)
        
        ttk.Label(axis_frame, text="Y Axis Field:").pack(side=tk.LEFT, padx=2)
        self.y_axis_combobox = ttk.Combobox(axis_frame, width=15)
        self.y_axis_combobox.pack(side=tk.LEFT, padx=2)
        
        # 鎿嶄綔鎸夐挳
        ttk.Button(
            axis_frame,
            text="Refresh Chart",
            command=self.update_chart
        ).pack(side=tk.LEFT, padx=5)

        ttk.Checkbutton(
            axis_frame,
            text="Mean + Range Shadow",
            variable=self.mean_shadow_enabled,
            command=self.update_chart
        ).pack(side=tk.LEFT, padx=5)

        ttk.Label(axis_frame, text="Mean Window:").pack(side=tk.LEFT, padx=(8,2))
        ttk.Spinbox(
            axis_frame,
            from_=1,
            to=5000,
            increment=1,
            textvariable=self.mean_shadow_window,
            width=6
        ).pack(side=tk.LEFT, padx=(0,5))
        
        # 鍙充晶鎺у埗闈㈡澘
        control_right = ttk.Frame(control_frame)
        control_right.pack(side=tk.RIGHT)

        # 閰嶈壊鏂规閫夋嫨
        ttk.Label(control_right, text="閰嶈壊鏂规:").pack(side=tk.LEFT, padx=(0,5))
        self.scheme_var = tk.StringVar(value=self.scheme_names_zh.get(self.current_scheme, self.current_scheme))
        self.scheme_combo = ttk.Combobox(
            control_right,
            textvariable=self.scheme_var,
            values=list(self.scheme_names_zh.values()),
            width=15,
            state='readonly'
        )
        self.scheme_combo.pack(side=tk.LEFT, padx=(0,10))
        self.scheme_combo.bind('<<ComboboxSelected>>', self.on_global_scheme_changed)

        # 淇濆瓨鎸夐挳
        ttk.Button(
            control_right,
            text="Save Chart",
            command=self.save_chart
        ).pack(side=tk.LEFT, padx=5)
        
        # 骞虫粦鍔熻兘鎺т欢
        options_frame = ttk.Frame(self.root, padding=(10, 0, 10, 5))
        options_frame.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(options_frame, text="Chart Size:").pack(side=tk.LEFT, padx=(0,5))
        ttk.Label(options_frame, text="Width:").pack(side=tk.LEFT, padx=(0,2))
        ttk.Spinbox(
            options_frame,
            from_=1,
            to=100,
            increment=0.5,
            textvariable=self.figure_width,
            width=5,
            command=self.apply_chart_size
        ).pack(side=tk.LEFT, padx=(0,5))

        ttk.Label(options_frame, text="Height:").pack(side=tk.LEFT, padx=(0,2))
        ttk.Spinbox(
            options_frame,
            from_=1,
            to=100,
            increment=0.5,
            textvariable=self.figure_height,
            width=5,
            command=self.apply_chart_size
        ).pack(side=tk.LEFT, padx=(0,5))

        ttk.Button(
            options_frame,
            text="Apply Size",
            command=self.apply_chart_size
        ).pack(side=tk.LEFT, padx=(0,15))

        ttk.Checkbutton(
            options_frame,
            text="Smooth Curve",
            variable=self.smooth_enabled,
            command=self.toggle_smooth_options
        ).pack(side=tk.LEFT, padx=5)
        
        self.smooth_frame = ttk.Frame(options_frame)
        
        ttk.Label(self.smooth_frame, text="Window:").pack(side=tk.LEFT)
        ttk.Spinbox(
            self.smooth_frame,
            from_=3,
            to=21,
            increment=2,
            textvariable=self.window_length,
            width=5
        ).pack(side=tk.LEFT)
        
        ttk.Label(self.smooth_frame, text="Order:").pack(side=tk.LEFT)
        ttk.Spinbox(
            self.smooth_frame,
            from_=2,
            to=5,
            textvariable=self.polyorder,
            width=3
        ).pack(side=tk.LEFT)
        
        # 鍒涘缓鏂囦欢鍒楄〃鍜屽浘琛ㄥ尯鍩?
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # 宸︿晶鏂囦欢鍒楄〃
        list_frame = ttk.LabelFrame(main_frame, text="Loaded Files", padding=5)
        list_frame.pack(side=tk.LEFT, fill=tk.Y, padx=5, pady=5)
        
        self.file_listbox = tk.Listbox(
            list_frame,
            width=30,
            height=20,
            selectmode=tk.EXTENDED,
            exportselection=False
        )
        self.file_listbox.pack(fill=tk.BOTH, expand=True)
        self.file_listbox.bind('<Double-Button-1>', self.toggle_selected_file_enabled)
        self.file_listbox.bind('<space>', self.toggle_selected_file_enabled)
        
        # 鏂囦欢鍒楄〃鎸夐挳
        btn_frame = ttk.Frame(list_frame)
        btn_frame.pack(fill=tk.X, pady=2)
        
        ttk.Button(
            btn_frame,
            text="Rename Line",
            command=self.rename_selected_file
        ).pack(side=tk.LEFT, padx=1)

        ttk.Button(
            btn_frame,
            text="Move Up",
            command=lambda: self.move_selected_files(-1)
        ).pack(side=tk.LEFT, padx=1)

        ttk.Button(
            btn_frame,
            text="Move Down",
            command=lambda: self.move_selected_files(1)
        ).pack(side=tk.LEFT, padx=1)

        ttk.Button(
            btn_frame,
            text="Change Color",
            command=self.change_file_color
        ).pack(side=tk.LEFT, padx=1)

        ttk.Button(
            btn_frame,
            text="Remove Selected",
            command=self.remove_selected_file
        ).pack(side=tk.LEFT, padx=1)
        
        # 鍥捐〃鍖哄煙
        chart_frame = ttk.Frame(main_frame)
        chart_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        self.chart_frame = chart_frame
        self.chart_holder = ttk.Frame(chart_frame)
        self.chart_holder.pack(anchor=tk.CENTER, expand=True)
        self.chart_holder.pack_propagate(False)
        self.chart_frame.bind('<Configure>', self.on_chart_frame_configure)
        
    def toggle_smooth_options(self):
        """Doc."""
        if self.smooth_enabled.get():
            self.smooth_frame.pack(side=tk.LEFT, padx=5)
        else:
            self.smooth_frame.pack_forget()

    def on_global_scheme_changed(self, event):
        """Doc."""
        chinese_name = self.scheme_var.get()
        new_scheme = self.scheme_names_reverse.get(chinese_name, chinese_name)
        if new_scheme != self.current_scheme:
            self.current_scheme = new_scheme
            self.available_colors = self.color_schemes[new_scheme].copy()
            self.color_index = 0  # 閲嶇疆棰滆壊绱㈠紩

            # 閲嶆柊涓烘墍鏈夋枃浠跺垎閰嶆柊閰嶈壊鏂规鐨勯鑹?
            for i, filename in enumerate(self.file_data.keys()):
                if i < len(self.available_colors):
                    self.file_colors[filename] = self.available_colors[i]
                else:
                    # 濡傛灉閰嶈壊鏂规棰滆壊涓嶅锛屽惊鐜娇鐢?
                    self.file_colors[filename] = self.available_colors[i % len(self.available_colors)]

            self.update_file_list()
            self.update_chart()
    
    def apply_smoothing(self, y_data):
        """Doc."""
        if not savgol_filter:
            messagebox.showerror("Error", "Please install scipy library: pip install scipy")
            return y_data
            
        window = self.window_length.get()
        polyorder = self.polyorder.get()
        
        # 纭繚绐楀彛涓哄鏁颁笖灏忎簬鏁版嵁闀垮害
        window = min(len(y_data)//2*2-1, window)  # 鏈€澶у彲鐢ㄥ鏁?
        window = max(3, window)
        if window % 2 == 0:
            window += 1
            
        try:
            return savgol_filter(y_data, window, polyorder)
        except Exception as e:
            messagebox.showerror("Smoothing Error", str(e))
            return y_data

    def get_mean_shadow_window(self):
        """Doc."""
        try:
            return max(1, int(self.mean_shadow_window.get()))
        except Exception:
            return 25

    def get_chart_size(self, show_error=True):
        try:
            width = float(self.figure_width.get())
            height = float(self.figure_height.get())
            if width <= 0 or height <= 0:
                raise ValueError
            return width, height
        except Exception:
            if show_error:
                messagebox.showerror("Invalid Size", "Please enter positive numbers for Width and Height.")
            return None

    def apply_chart_size(self, redraw=True):
        size = self.get_chart_size()
        if not size:
            return False

        if hasattr(self, 'figure'):
            old_size = getattr(self, 'target_chart_inches', None)
            new_size = (round(size[0], 6), round(size[1], 6))
            self.target_chart_inches = new_size
            self.figure.set_size_inches(size[0], size[1], forward=True)
            if old_size != new_size and hasattr(self, 'canvas'):
                self.rebuild_chart_canvas()
            elif hasattr(self, 'canvas'):
                self.resize_chart_widget(size[0], size[1])
            if redraw and hasattr(self, 'canvas'):
                if len(self.figure.axes) > 0:
                    self.figure.tight_layout(pad=1.2)
                self.canvas.draw()
                self.canvas.get_tk_widget().update_idletasks()
        return True
    
    def save_chart(self):
        """Doc."""
        if not hasattr(self, 'figure') or len(self.figure.axes) == 0:
            messagebox.showwarning("Warning", "Please generate a chart first")
            return
        if not self.apply_chart_size(redraw=False):
            return
            
        filetypes = [
            ('PNG Image', '*.png'),
            ('JPEG Image', '*.jpg'),
            ('PDF Document', '*.pdf'),
            ('SVG Vector', '*.svg')
        ]
        
        path = filedialog.asksaveasfilename(
            filetypes=filetypes,
            defaultextension=".png",
            initialdir=self.last_save_dir
        )
        
        if path:
            self.last_save_dir = os.path.dirname(path)
            try:
                width, height = self.get_chart_size()
                self.figure.set_size_inches(width, height, forward=True)
                self.figure.savefig(path, dpi=300, bbox_inches='tight')
                self.enforce_chart_aspect()
                messagebox.showinfo("Success", f"Chart saved to: {path}")
            except Exception as e:
                messagebox.showerror("Save Failed", str(e))
    
    def init_chart(self):
        # 鍒濆鍖栧浘琛?        width, height = self.get_chart_size(show_error=False)
        width, height = self.get_chart_size(show_error=False)
        self.target_chart_inches = (round(width, 6), round(height, 6))
        self.figure = Figure(figsize=(width, height))
        self.canvas = FigureCanvasTkAgg(self.figure, master=self.chart_holder)
        self.resize_chart_widget(width, height)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def rebuild_chart_canvas(self):
        old_widget = self.canvas.get_tk_widget()
        old_widget.pack_forget()
        old_widget.destroy()
        self.canvas = FigureCanvasTkAgg(self.figure, master=self.chart_holder)
        width, height = self.get_chart_size(show_error=False)
        self.resize_chart_widget(width, height)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.chart_frame.update_idletasks()

    def resize_chart_widget(self, width, height):
        dpi = self.figure.get_dpi()
        self.target_chart_width = max(1, int(width * dpi))
        self.target_chart_height = max(1, int(height * dpi))
        pixel_width, pixel_height = self.get_fitted_chart_pixels()
        self.chart_holder.configure(width=pixel_width, height=pixel_height)
        self.canvas.get_tk_widget().configure(width=pixel_width, height=pixel_height)
        self.figure.set_size_inches(
            pixel_width / dpi,
            pixel_height / dpi,
            forward=True
        )
        self.chart_frame.update_idletasks()

    def get_fitted_chart_pixels(self):
        target_width = getattr(self, 'target_chart_width', 1200)
        target_height = getattr(self, 'target_chart_height', 800)

        available_width = max(1, self.chart_frame.winfo_width())
        available_height = max(1, self.chart_frame.winfo_height())
        if available_width <= 1 or available_height <= 1:
            return target_width, target_height

        scale = min(1.0, available_width / target_width, available_height / target_height)
        return max(1, int(target_width * scale)), max(1, int(target_height * scale))

    def enforce_chart_aspect(self):
        if not hasattr(self, 'canvas') or not hasattr(self, 'target_chart_width'):
            return

        pixel_width, pixel_height = self.get_fitted_chart_pixels()
        widget = self.canvas.get_tk_widget()
        figure_width = int(round(self.figure.get_figwidth() * self.figure.get_dpi()))
        figure_height = int(round(self.figure.get_figheight() * self.figure.get_dpi()))
        if (
            widget.winfo_width() == pixel_width
            and widget.winfo_height() == pixel_height
            and figure_width == pixel_width
            and figure_height == pixel_height
        ):
            return

        self.chart_holder.configure(width=pixel_width, height=pixel_height)
        widget.configure(width=pixel_width, height=pixel_height)
        self.figure.set_size_inches(
            pixel_width / self.figure.get_dpi(),
            pixel_height / self.figure.get_dpi(),
            forward=True
        )
        if len(self.figure.axes) > 0:
            self.figure.tight_layout(pad=1.2)
        self.canvas.draw_idle()

    def on_chart_frame_configure(self, event):
        self.root.after_idle(self.enforce_chart_aspect)
    
    def add_multiple_files(self):
        """Doc."""
        file_paths = filedialog.askopenfilenames(
            filetypes=[
                ("Data files", "*.json *.xlsx *.xls *.csv *.txt"),
                ("JSON files", "*.json"),
                ("Excel files", "*.xlsx *.xls"),
                ("CSV files", "*.csv"),
                ("Text files", "*.txt"),
                ("All files", "*.*"),
            ],
            title="Select Data Files - Multiple Selection Supported",
            initialdir=self.last_data_dir
        )
        
        if file_paths:
            self.last_data_dir = os.path.dirname(file_paths[0])
            loaded_count = 0
            error_files = []
            
            for file_path in file_paths:
                try:
                    if self.load_file_data(file_path):
                        filename = os.path.basename(file_path)
                        
                        # 妫€鏌ユ槸鍚﹀凡缁忓姞杞戒簡璇ユ枃浠?
                        if filename in self.file_data:
                            # 濡傛灉鏂囦欢宸插瓨鍦紝娣诲姞鏁板瓧鍚庣紑
                            base_name, ext = os.path.splitext(filename)
                            counter = 1
                            while f"{base_name}_{counter}{ext}" in self.file_data:
                                counter += 1
                            filename = f"{base_name}_{counter}{ext}"
                        
                        self.file_data[filename] = self.temp_data
                        
                        # 鍒嗛厤棰滆壊锛堜娇鐢ㄥ綋鍓嶉厤鑹叉柟妗堬級
                        color = self.available_colors[self.color_index % len(self.available_colors)]
                        self.file_colors[filename] = color
                        self.color_index += 1
                        
                        # 璁剧疆榛樿鏍囩涓烘枃浠跺悕
                        self.file_labels[filename] = filename
                        self.file_enabled[filename] = True
                        
                        loaded_count += 1
                except Exception as e:
                    error_files.append(f"{file_path}: {str(e)}")
            
            if loaded_count > 0:
                # 鏇存柊鏂囦欢鍒楄〃鏄剧ず
                self.update_file_list()
                # 鏇存柊鍧愭爣杞撮€夐」
                self.update_axis_options()
                
                success_msg = f"{loaded_count} file(s) loaded successfully"
                if error_files:
                    success_msg += f"\n\nFailed files:\n" + "\n".join(error_files[:3])  # 鏈€澶氭樉绀?涓敊璇?
                
                messagebox.showinfo("Load Result", success_msg)
    
    def load_file_data(self, file_path):
        """Doc."""
        try:
            ext = os.path.splitext(file_path)[1].lower()
            if ext != ".json":
                if pd is None:
                    messagebox.showerror("Error", "Please install pandas/openpyxl to load Excel, CSV, or TXT files.")
                    return False

                if ext in (".xlsx", ".xls"):
                    df = pd.read_excel(file_path)
                elif ext == ".csv":
                    df = pd.read_csv(file_path)
                elif ext == ".txt":
                    df = pd.read_csv(file_path, sep=None, engine="python")
                else:
                    return False

                self.temp_data = {
                    str(column): df[column].dropna().tolist()
                    for column in df.columns
                }
                return True

            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                
            # 寮哄埗杞崲涓哄瓧鍏告牸寮?
            if not isinstance(data, dict):
                data = {"data": [data]}
                
            # 杞崲鎵€鏈夊€间负鍒楄〃
            processed_data = {}
            for k, v in data.items():
                if not isinstance(v, list):
                    processed_data[k] = [v]
                else:
                    processed_data[k] = v
                    
            self.temp_data = processed_data
            return True
        except Exception as e:
            print(f"Failed to load {file_path}: {e}")
            return False
    
    def update_file_list(self):
        """Doc."""
        self.file_listbox.delete(0, tk.END)
        for filename in self.file_data.keys():
            label = self.file_labels.get(filename, filename)
            color = self.file_colors.get(filename, 'black')
            enabled = self.file_enabled.get(filename, True)
            checked = "[x]" if enabled else "[ ]"
            self.file_listbox.insert(tk.END, f"{checked} {label} ({filename})")
            
            # 璁剧疆棰滆壊锛堝鏋滃彲鑳界殑璇濓級
            try:
                index = list(self.file_data.keys()).index(filename)
                self.file_listbox.itemconfig(index, {'fg': color if enabled else 'gray'})
            except:
                pass
    
    def update_axis_options(self):
        """Doc."""
        if not self.file_data:
            return
            
        # 鑾峰彇鎵€鏈夋枃浠剁殑鍏卞悓瀛楁
        all_keys = set()
        for data in self.file_data.values():
            all_keys.update(data.keys())
        
        if all_keys:
            sorted_keys = sorted(all_keys)
            keys = ['num'] + sorted_keys
            self.x_axis_combobox['values'] = keys
            self.y_axis_combobox['values'] = sorted_keys
            
            # 璁剧疆榛樿鍊?
            if not self.x_axis_combobox.get():
                self.x_axis_combobox.set('episode' if 'episode' in all_keys else 'num')
            if not self.y_axis_combobox.get() and all_keys:
                self.y_axis_combobox.set('reward' if 'reward' in all_keys else sorted_keys[0])

    def get_selected_filenames(self):
        """Doc."""
        filenames = list(self.file_data.keys())
        return [
            filenames[index]
            for index in self.file_listbox.curselection()
            if 0 <= index < len(filenames)
        ]

    def get_enabled_filenames(self):
        return [
            filename for filename in self.file_data.keys()
            if self.file_enabled.get(filename, True)
        ]

    def toggle_selected_file_enabled(self, event=None):
        filenames = list(self.file_data.keys())
        if event is not None and getattr(event, 'num', None) == 1:
            index = self.file_listbox.nearest(event.y)
            selected_files = [filenames[index]] if 0 <= index < len(filenames) else []
        else:
            selected_files = self.get_selected_filenames()
        if not selected_files:
            return "break"

        for filename in selected_files:
            self.file_enabled[filename] = not self.file_enabled.get(filename, True)

        self.update_file_list()
        self.restore_file_selection(selected_files)
        self.update_chart()
        return "break"

    def get_single_selected_filename(self, action_name):
        """Doc."""
        selected_files = self.get_selected_filenames()
        if not selected_files:
            messagebox.showwarning("Warning", "Please select a file first")
            return None
        if len(selected_files) > 1:
            messagebox.showwarning("Warning", f"Please select only one file to {action_name.lower()}")
            return None
        return selected_files[0]

    def rebuild_file_order(self, ordered_filenames):
        self.file_data = OrderedDict(
            (filename, self.file_data[filename])
            for filename in ordered_filenames
        )

    def restore_file_selection(self, selected_filenames):
        selected_set = set(selected_filenames)
        self.file_listbox.selection_clear(0, tk.END)
        for index, filename in enumerate(self.file_data.keys()):
            if filename in selected_set:
                self.file_listbox.selection_set(index)

    def move_selected_files(self, direction):
        selected_indices = list(self.file_listbox.curselection())
        if not selected_indices:
            messagebox.showwarning("Warning", "Please select at least one file first")
            return

        filenames = list(self.file_data.keys())
        if direction < 0 and selected_indices[0] == 0:
            return
        if direction > 0 and selected_indices[-1] == len(filenames) - 1:
            return

        new_order = filenames[:]
        if direction < 0:
            for index in selected_indices:
                new_order[index - 1], new_order[index] = new_order[index], new_order[index - 1]
        else:
            for index in reversed(selected_indices):
                new_order[index], new_order[index + 1] = new_order[index + 1], new_order[index]

        selected_filenames = [filenames[index] for index in selected_indices]
        self.rebuild_file_order(new_order)
        self.update_file_list()
        self.restore_file_selection(selected_filenames)
        self.update_chart()
    
    def rename_selected_file(self):
        """Doc."""
        filename = self.get_single_selected_filename("Rename Line")
        if not filename:
            return

        new_label = simpledialog.askstring(
            "Rename Line",
            f"Enter new line name for '{filename}':",
            initialvalue=self.file_labels.get(filename, filename)
        )

        if new_label and new_label.strip():
            self.file_labels[filename] = new_label.strip()
            self.update_file_list()
            self.update_chart()

    def change_file_color(self):
        """Doc."""
        filename = self.get_single_selected_filename("Change Color")
        if not filename:
            return

        current_color = self.file_colors.get(filename, '#1f77b4')

        # 鏄剧ず棰滆壊閫夋嫨鍣ㄥ璇濇
        color_picker = ColorPickerDialog(self.root, current_color, self.color_schemes)
        new_color, selected_scheme = color_picker.show()

        if new_color != current_color:
            self.file_colors[filename] = new_color
            if selected_scheme:
                self.current_scheme = selected_scheme
                # 鏇存柊榛樿棰滆壊鍒楄〃
                self.available_colors = self.color_schemes[self.current_scheme].copy()
            self.update_file_list()
            self.update_chart()

            # 鏄剧ず棰滆壊鏇存敼鎴愬姛娑堟伅
            messagebox.showinfo("鎴愬姛", f"'{filename}' 鐨勯鑹插凡鏇存敼涓?{new_color}")
    
    def remove_selected_file(self):
        """Doc."""
        selected_files = self.get_selected_filenames()
        if not selected_files:
            messagebox.showwarning("Warning", "Please select a file first")
            return

        if len(selected_files) == 1:
            confirm_message = f"Remove file '{selected_files[0]}'?"
        else:
            confirm_message = f"Remove {len(selected_files)} selected files?"

        if messagebox.askyesno("Confirm", confirm_message):
            for filename in selected_files:
                del self.file_data[filename]
                del self.file_labels[filename]
                del self.file_colors[filename]
                self.file_enabled.pop(filename, None)
            
            self.update_file_list()
            self.update_chart()
            
            if not self.file_data:
                self.x_axis_combobox['values'] = []
                self.y_axis_combobox['values'] = []
    
    def clear_all_files(self):
        """Doc."""
        if not self.file_data:
            return

        if messagebox.askyesno("Confirm", "Clear all files?"):
            self.file_data.clear()
            self.file_labels.clear()
            self.file_colors.clear()
            self.file_enabled.clear()
            self.color_index = 0

            self.file_listbox.delete(0, tk.END)
            self.x_axis_combobox['values'] = []
            self.y_axis_combobox['values'] = []

            self.update_chart()
    
    def validate_entries(self):
        """Doc."""
        x_key = self.x_axis_combobox.get().strip()
        y_key = self.y_axis_combobox.get().strip()
        
        if not x_key or not y_key:
            return False
            
        enabled_files = self.get_enabled_filenames()
        if not enabled_files:
            return False
            
        # 妫€鏌ヨ嚦灏戞湁涓€涓枃浠跺寘鍚墍闇€鐨勫瓧娈?
        for filename in enabled_files:
            data = self.file_data[filename]
            if y_key in data:
                if x_key == 'num' or x_key in data:
                    return True
        
        return False

    def _is_sequence_collection(self, value):
        """Doc."""
        return isinstance(value, (list, tuple))

    def _contains_nested_series(self, values):
        """Doc."""
        if not self._is_sequence_collection(values):
            return False
        return any(self._is_sequence_collection(item) for item in values)

    def _clean_xy_series(self, raw_x, raw_y, use_index_x):
        """Doc."""
        if not self._is_sequence_collection(raw_y):
            return None

        y_data = []
        for y in raw_y:
            try:
                y_data.append(float(y))
            except (ValueError, TypeError):
                continue

        if not y_data:
            return None

        if use_index_x:
            x_data = list(range(len(y_data)))
        else:
            if not self._is_sequence_collection(raw_x):
                return None

            x_data = []
            for x in raw_x:
                try:
                    x_data.append(float(x))
                except (ValueError, TypeError):
                    continue

        min_length = min(len(x_data), len(y_data))
        filtered_x, filtered_y = [], []
        for i in range(min_length):
            if x_data[i] <= 60000:
                filtered_x.append(x_data[i])
                filtered_y.append(y_data[i])

        if not filtered_x:
            return None

        return filtered_x, filtered_y

    def extract_series_from_file(self, filename, data, x_key, y_key):
        """Doc."""
        if y_key not in data:
            return []

        raw_y = data[y_key]
        if self._contains_nested_series(raw_y):
            y_series_list = [
                item for item in raw_y
                if self._is_sequence_collection(item)
            ]
        else:
            y_series_list = [raw_y]

        if not y_series_list:
            return []

        if x_key == 'num':
            x_series_list = [None] * len(y_series_list)
            use_index_x = True
        else:
            if x_key not in data:
                return []

            raw_x = data[x_key]
            use_index_x = False

            if self._contains_nested_series(raw_x) and len(raw_x) == len(y_series_list):
                x_series_list = list(raw_x)
            else:
                x_series_list = [raw_x] * len(y_series_list)

        extracted = []
        for idx, raw_y_series in enumerate(y_series_list):
            raw_x_series = x_series_list[idx]
            cleaned = self._clean_xy_series(raw_x_series, raw_y_series, use_index_x)
            if not cleaned:
                continue

            x_data, y_data = cleaned
            series_name = filename if len(y_series_list) == 1 else f"{filename}#{idx + 1}"
            extracted.append((series_name, list(x_data), list(y_data)))

        return extracted
    
    def normalize_series(self, extracted):
        """Doc."""
        normalized = []
        for series_name, x_data, y_data in extracted:
            normalized.append((
                series_name,
                list(x_data),
                list(self.apply_smoothing(y_data)) if self.smooth_enabled.get() else list(y_data)
            ))
        return normalized

    def process_file_data(self, filename, data, x_key, y_key):
        """Doc."""
        try:
            normalized = self.normalize_series(self.extract_series_from_file(filename, data, x_key, y_key))
            if not normalized:
                return None
            if len(normalized) == 1:
                _, x_data, y_data = normalized[0]
                return x_data, y_data
            stats = self.calculate_series_stats(normalized, include_range=True)
            return (stats[0], stats[1]) if stats else None
        except Exception:
            return None

    def calculate_series_stats(self, series, include_range=False):
        """Doc."""
        if not series:
            return None

        min_length = min(len(y_data) for _, _, y_data in series)
        if min_length <= 0:
            return None

        x_data = series[0][1][:min_length]
        mean_y, std_y = [], []
        min_y, max_y = ([] if include_range else None), ([] if include_range else None)

        for i in range(min_length):
            values = [y_data[i] for _, _, y_data in series]
            mean_value = sum(values) / len(values)
            mean_y.append(mean_value)
            if include_range:
                min_y.append(min(values))
                max_y.append(max(values))

            if len(values) <= 1:
                std_y.append(0.0)
            else:
                variance = sum((value - mean_value) ** 2 for value in values) / len(values)
                std_y.append(variance ** 0.5)

        return (x_data, mean_y, std_y, min_y, max_y) if include_range else (x_data, mean_y, std_y)

    def calculate_moving_stats(self, y_data, window_size):
        """Doc."""
        if not y_data:
            return [], []

        window_size = max(1, min(window_size, len(y_data)))
        mean_y, std_y = [], []

        for i in range(len(y_data)):
            start = max(0, i - window_size + 1)
            window_values = y_data[start:i + 1]
            mean_value = sum(window_values) / len(window_values)
            mean_y.append(mean_value)

            if len(window_values) <= 1:
                std_y.append(0.0)
            else:
                variance = sum((value - mean_value) ** 2 for value in window_values) / len(window_values)
                std_y.append(variance ** 0.5)

        return mean_y, std_y

    def plot_line(self, ax, x_data, y_data, color, label, linewidth, alpha=0.95):
        ax.plot(
            x_data,
            y_data,
            linestyle='-',
            color=color,
            linewidth=linewidth,
            label=label,
            marker='None',
            alpha=alpha,
            zorder=10
        )

    def format_chart_title(self, title):
        figure_width = max(1.0, self.figure.get_figwidth())
        max_chars = max(22, int(figure_width * 10))
        return "\n".join(textwrap.wrap(title, width=max_chars, break_long_words=False))

    def finalize_chart(self, ax, x_key, y_key, title, legend_kwargs):
        ax.set_title(self.format_chart_title(title), fontsize=12, pad=12)
        ax.legend(**legend_kwargs)
        ax.set_xlabel(x_key if x_key != 'num' else 'Data Point Index', fontsize=12, labelpad=10)
        ax.set_ylabel(y_key, fontsize=12, labelpad=10)
        ax.set_axisbelow(True)
        ax.grid(True, linestyle='--', alpha=0.7, zorder=0)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        self.figure.tight_layout(pad=1.2)
        self.canvas.draw()

    def plot_file_mean_shadow(self, ax, filename, data, x_key, y_key):
        """Doc."""
        print(f"Processing mean shadow for file: {filename}")
        print(f"Available fields: {list(data.keys())}")

        normalized_series = self.normalize_series(self.extract_series_from_file(filename, data, x_key, y_key))
        if not normalized_series:
            print(f"Skipping {filename}: no valid data for mean shadow")
            return False

        color = self.file_colors.get(filename, 'steelblue')
        line_label = self.file_labels.get(filename, filename)

        if len(normalized_series) > 1:
            mean_std = self.calculate_series_stats(normalized_series)
            if not mean_std:
                print(f"Skipping {filename}: failed to calculate internal mean/std")
                return False

            x_data, mean_y, std_y = mean_std
            lower_y = [mean - 0.5 * std for mean, std in zip(mean_y, std_y)]
            upper_y = [mean + 0.5 * std for mean, std in zip(mean_y, std_y)]

            ax.fill_between(
                x_data,
                lower_y,
                upper_y,
                color=color,
                alpha=0.15,
                edgecolor='none',
                zorder=1
            )
            self.plot_line(ax, x_data, mean_y, color, line_label, 2.0)
            print(f"Plotted mean shadow for {filename}: {len(normalized_series)} internal series")
            return True

        _, x_data, raw_y = normalized_series[0]
        mean_window = self.get_mean_shadow_window()
        mean_y, std_y = self.calculate_moving_stats(raw_y, window_size=mean_window)

        lower_y = [mean - 0.5 * std for mean, std in zip(mean_y, std_y)]
        upper_y = [mean + 0.5 * std for mean, std in zip(mean_y, std_y)]

        ax.fill_between(
            x_data,
            lower_y,
            upper_y,
            color=color,
            alpha=0.15,
            edgecolor='none',
            zorder=1
        )
        self.plot_line(ax, x_data, mean_y, color, line_label, 2.0)
        print(f"Plotted single-series mean shadow for {filename}: {len(x_data)} data points")
        return True

    def plot_single_series(self, ax, filename, data, x_key, y_key):
        """Doc."""
        print(f"Processing file: {filename}")
        print(f"Available fields: {list(data.keys())}")

        if y_key not in data:
            print(f"Skipping {filename}: missing {y_key}")
            return False

        processed = self.process_file_data(filename, data, x_key, y_key)
        if not processed or not all(len(d) > 0 for d in processed):
            print(f"Skipping {filename}: no valid data")
            return False

        x_data, y_data = processed
        print(f"Plotting {filename}: {len(x_data)} data points")

        line_label = self.file_labels.get(filename, filename)
        color = self.file_colors.get(filename, 'steelblue')

        self.plot_line(ax, x_data, y_data, color, line_label, 1, alpha=0.8)
        return True

    def update_chart(self):
        """Doc."""
        if self.file_data and not self.get_enabled_filenames():
            self.figure.clear()
            self.canvas.draw()
            self.canvas.get_tk_widget().update_idletasks()
            return

        if not self.validate_entries():
            return
        if not self.apply_chart_size(redraw=False):
            return
        self.chart_frame.update_idletasks()
        self.enforce_chart_aspect()
            
        x_key = self.x_axis_combobox.get().strip()
        y_key = self.y_axis_combobox.get().strip()
        enabled_files = self.get_enabled_filenames()
        
        self.figure.clear()
        self.canvas.draw()
        self.canvas.get_tk_widget().update_idletasks()
        ax = self.figure.add_subplot(111)
        
        lines_plotted = 0
        
        # 璋冭瘯淇℃伅
        print(f"Attempting to plot {len(self.file_data)} files...")
        print(f"X axis: {x_key}, Y axis: {y_key}")

        if self.mean_shadow_enabled.get():
            selected_files = self.get_selected_filenames()
            enabled_set = set(enabled_files)
            mean_shadow_files = [
                filename for filename in (selected_files if selected_files else enabled_files)
                if filename in enabled_set
            ]

            for filename in enabled_files:
                data = self.file_data[filename]
                if filename in mean_shadow_files:
                    if self.plot_file_mean_shadow(ax, filename, data, x_key, y_key):
                        lines_plotted += 1
                else:
                    if self.plot_single_series(ax, filename, data, x_key, y_key):
                        lines_plotted += 1

            if lines_plotted > 0:
                chart_title = f"{'Selected ' if selected_files else ''}Per-File Mean + Range Shadow - {y_key}"
                self.finalize_chart(ax, x_key, y_key, chart_title, {'loc': 'best', 'frameon': False})
            else:
                self.figure.clear()
                self.canvas.draw()
                self.canvas.get_tk_widget().update_idletasks()
                messagebox.showwarning("Warning", "No data to plot")
            return
        
        # 涓烘瘡涓枃浠剁粯鍒剁嚎鏉?
        for filename in enabled_files:
            data = self.file_data[filename]
            if self.plot_single_series(ax, filename, data, x_key, y_key):
                lines_plotted += 1
        
        print(f"Total lines plotted: {lines_plotted}")
        
        if lines_plotted > 0:
            self.finalize_chart(
                ax, x_key, y_key,
                f"Multi-File Data Comparison - {y_key}",
                {'loc': 'best', 'frameon': True, 'fancybox': True, 'shadow': True}
            )
        else:
            self.figure.clear()
            self.canvas.draw()
            self.canvas.get_tk_widget().update_idletasks()
            messagebox.showwarning("Warning", "No data to plot")


if __name__ == "__main__":
    root = tk.Tk()
    app = MultiCurveChartApp(root)
    root.mainloop()
