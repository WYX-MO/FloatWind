from re import X
import sys
import os
import time
import platform
import json
from pathlib import Path
import subprocess
import cv2
import numpy as np
import pytesseract
import requests
from PIL import Image, ImageDraw, ImageFont
from dotenv import load_dotenv
from numba.cuda.cudadrv.driver import AutoFreePointer
from PIL import ImageGrab
from PyQt5.QtWidgets import (
    QApplication, QWidget, QPushButton, QVBoxLayout, QLabel, QFileDialog,
    QMainWindow, QHBoxLayout, QFrame, QMessageBox, QLineEdit, QComboBox,
    QCheckBox, QSlider, QTabWidget, QGroupBox, QFormLayout, QSpinBox
)
from PyQt5.QtCore import Qt, QRect, QPoint, pyqtSignal, QTimer, QSettings
from PyQt5.QtGui import (
    QPixmap, QPainter, QPen, QColor, QScreen, QImage,
    QCursor, QFont
)
from ultralytics import YOLO
from manga_ocr import MangaOcr
from transformers import AutoTokenizer, VisionEncoderDecoderModel

# 常量定义
IMAGE_PATH = r"E:\pyLearn\imgs\comic\\1 (3).png"
TESSERACT_PATH = r"E:\pyLearn\reses\tesseract.exe"
YOLO_MODEL_PATH = r"C:\Users\17396\Desktop\勇者之路\runs\detect\manga_1014\weights\best.pt"
DEEPSEEK_API_KEY = "sk-2b814ccebc6e4d90b76ef40d2dd36f83"
DEEPSEEK_API_URL = "https://api.deepseek.com/v1"

# 处理类型常量
BLANK = 1
GAUSSIAN = 2

# 全局变量
image_origin_translated = []
img_o_t = [None, None]

# 配置Tesseract路径
pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH

# 加载环境变量
load_dotenv()

class Settings:
    """设置类"""
    def __init__(self):
        self.deepseek_api_key = DEEPSEEK_API_KEY
        self.deepseek_api_url = DEEPSEEK_API_URL
        self.yolo_model_path = YOLO_MODEL_PATH
        self.tesseract_path = TESSERACT_PATH
        self.theme = "dark"  # dark/light
        self.window_opacity = 95
        self.always_on_top = True
        self.ocr_engine = "manga_ocr"  # manga_ocr/tesseract
        self.source_language = "ja"
        self.target_language = "zh"
        self.font_size = 12
        
    def save_to_file(self, filename="settings.json"):
        """保存设置到文件"""
        settings_dict = {
            'deepseek_api_key': self.deepseek_api_key,
            'yolo_model_path': self.yolo_model_path,
            'tesseract_path': self.tesseract_path,
            'theme': self.theme,
            'window_opacity': self.window_opacity,
            'always_on_top': self.always_on_top,
            'ocr_engine': self.ocr_engine,
            'source_language': self.source_language,
            'target_language': self.target_language,
            'font_size': self.font_size
        }
        try:
            with open(filename, 'w', encoding='utf-8') as f:
                json.dump(settings_dict, f, indent=4, ensure_ascii=False)
        except Exception as e:
            print(f"保存设置失败: {e}")
    
    def load_from_file(self, filename="settings.json"):
        """从文件加载设置"""
        try:
            if os.path.exists(filename):
                with open(filename, 'r', encoding='utf-8') as f:
                    settings_dict = json.load(f)
                    for key, value in settings_dict.items():
                        if hasattr(self, key):
                            setattr(self, key, value)
        except Exception as e:
            print(f"加载设置失败: {e}")

class SettingsWindow(QWidget):
    """设置窗口"""
    def __init__(self, parent=None, settings=None):
        super().__init__(parent)
        self.settings = settings
        self.setWindowTitle("设置")
        self.setGeometry(300, 300,600 ,600)
        self.setWindowFlags(self.windowFlags() | Qt.WindowStaysOnTopHint)
        self.init_ui()
        self.show_settings()
    def show_settings(self):
        """显示设置窗口"""
        try:
            print("开始创建设置窗口...")
            self.settings_window = SettingsWindow(self, self.settings)
            print("设置窗口创建成功")
            
            # 先显示窗口，再设置模态
            self.settings_window.show()
            print("调用show()后窗口是否可见:", self.settings_window.isVisible())
            
            # 确保窗口在前台
            self.settings_window.raise_()
            self.settings_window.activateWindow()
            
            # 设置窗口焦点
            self.settings_window.setFocus()
            
            print("设置窗口显示完成")
            
        except Exception as e:
            print(f"显示设置窗口时出错: {e}")
            import traceback
            traceback.print_exc()
    def init_ui(self):
        """初始化UI"""
        layout = QVBoxLayout()
        
        # 创建标签页
        tab_widget = QTabWidget()
        
        # 基本设置标签页
        basic_tab = QWidget()
        basic_layout = QFormLayout()
        
        # API设置
        api_group = QGroupBox("API设置")
        api_layout = QFormLayout()
        
        self.api_key_edit = QLineEdit()
        self.api_key_edit.setText(self.settings.deepseek_api_key)
        self.api_key_edit.setEchoMode(QLineEdit.Password)
        api_layout.addRow("DeepSeek API密钥:", self.api_key_edit)
        
        self.api_url_edit = QLineEdit()
        self.api_url_edit.setText(self.settings.deepseek_api_url)
        api_layout.addRow("API URL:", self.api_url_edit)
        
        api_group.setLayout(api_layout)
        basic_layout.addRow(api_group)
        
        # 路径设置
        path_group = QGroupBox("路径设置")
        path_layout = QFormLayout()
        
        self.tesseract_edit = QLineEdit()
        self.tesseract_edit.setText(self.settings.tesseract_path)
        path_layout.addRow("Tesseract路径:", self.tesseract_edit)
        
        self.tesseract_browse_btn = QPushButton("浏览")
        self.tesseract_browse_btn.clicked.connect(self.browse_tesseract_path)
        path_layout.addRow("", self.tesseract_browse_btn)
        
        self.yolo_edit = QLineEdit()
        self.yolo_edit.setText(self.settings.yolo_model_path)
        path_layout.addRow("YOLO模型路径:", self.yolo_edit)
        
        self.yolo_browse_btn = QPushButton("浏览")
        self.yolo_browse_btn.clicked.connect(self.browse_yolo_path)
        path_layout.addRow("", self.yolo_browse_btn)
        
        path_group.setLayout(path_layout)
        basic_layout.addRow(path_group)
        
        basic_tab.setLayout(basic_layout)
        
        # 外观设置标签页
        appearance_tab = QWidget()
        appearance_layout = QFormLayout()
        
        # 主题设置
        self.theme_combo = QComboBox()
        self.theme_combo.addItems(["暗色主题", "浅色主题"])
        self.theme_combo.setCurrentText("暗色主题" if self.settings.theme == "dark" else "浅色主题")
        appearance_layout.addRow("主题:", self.theme_combo)
        
        # 窗口透明度
        self.opacity_slider = QSlider(Qt.Horizontal)
        self.opacity_slider.setRange(50, 100)
        self.opacity_slider.setValue(self.settings.window_opacity)
        self.opacity_label = QLabel(f"{self.settings.window_opacity}%")
        self.opacity_slider.valueChanged.connect(
            lambda value: self.opacity_label.setText(f"{value}%")
        )
        opacity_layout = QHBoxLayout()
        opacity_layout.addWidget(self.opacity_slider)
        opacity_layout.addWidget(self.opacity_label)
        appearance_layout.addRow("窗口透明度:", opacity_layout)
        
        # 窗口置顶
        self.always_top_check = QCheckBox()
        self.always_top_check.setChecked(self.settings.always_on_top)
        appearance_layout.addRow("窗口始终置顶:", self.always_top_check)
        
        # 字体大小
        self.font_size_spin = QSpinBox()
        self.font_size_spin.setRange(8, 20)
        self.font_size_spin.setValue(self.settings.font_size)
        appearance_layout.addRow("字体大小:", self.font_size_spin)
        
        appearance_tab.setLayout(appearance_layout)
        
        # OCR设置标签页
        ocr_tab = QWidget()
        ocr_layout = QFormLayout()
        
        # OCR引擎选择
        self.ocr_engine_combo = QComboBox()
        self.ocr_engine_combo.addItems(["MangaOCR", "Tesseract"])
        self.ocr_engine_combo.setCurrentText(
            "MangaOCR" if self.settings.ocr_engine == "manga_ocr" else "Tesseract"
        )
        ocr_layout.addRow("OCR引擎:", self.ocr_engine_combo)
        
        # 语言设置
        self.source_lang_combo = QComboBox()
        self.source_lang_combo.addItems(["日语", "英语", "中文"])
        self.source_lang_combo.setCurrentText({
            "ja": "日语", "en": "英语", "zh": "中文"
        }.get(self.settings.source_language, "日语"))
        ocr_layout.addRow("源语言:", self.source_lang_combo)
        
        self.target_lang_combo = QComboBox()
        self.target_lang_combo.addItems(["中文", "英语", "日语"])
        self.target_lang_combo.setCurrentText({
            "zh": "中文", "en": "英语", "ja": "日语"
        }.get(self.settings.target_language, "中文"))
        ocr_layout.addRow("目标语言:", self.target_lang_combo)
        
        ocr_tab.setLayout(ocr_layout)
        
        # 添加标签页
        tab_widget.addTab(basic_tab, "基本设置")
        tab_widget.addTab(appearance_tab, "外观设置")
        tab_widget.addTab(ocr_tab, "OCR设置")
        
        # 按钮布局
        button_layout = QHBoxLayout()
        self.save_btn = QPushButton("保存")
        self.save_btn.clicked.connect(self.save_settings)
        self.cancel_btn = QPushButton("取消")
        self.cancel_btn.clicked.connect(self.close)
        
        button_layout.addWidget(self.save_btn)
        button_layout.addWidget(self.cancel_btn)
        
        layout.addWidget(tab_widget)
        layout.addLayout(button_layout)
        
        self.setLayout(layout)
    
    def browse_tesseract_path(self):
        """浏览Tesseract路径"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择Tesseract可执行文件", "", "Executable Files (*.exe)"
        )
        if file_path:
            self.tesseract_edit.setText(file_path)
    
    def browse_yolo_path(self):
        """浏览YOLO模型路径"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择YOLO模型文件", "", "Model Files (*.pt)"
        )
        if file_path:
            self.yolo_edit.setText(file_path)
    
    def save_settings(self):
        """保存设置"""
        # 更新设置对象
        self.settings.deepseek_api_key = self.api_key_edit.text()
        self.settings.deepseek_api_url = self.api_url_edit.text()
        self.settings.tesseract_path = self.tesseract_edit.text()
        self.settings.yolo_model_path = self.yolo_edit.text()
        self.settings.theme = "dark" if self.theme_combo.currentText() == "暗色主题" else "light"
        self.settings.window_opacity = self.opacity_slider.value()
        self.settings.always_on_top = self.always_top_check.isChecked()
        self.settings.ocr_engine = "manga_ocr" if self.ocr_engine_combo.currentText() == "MangaOCR" else "tesseract"
        self.settings.font_size = self.font_size_spin.value()
        
        # 语言映射
        lang_map = {"日语": "ja", "英语": "en", "中文": "zh"}
        self.settings.source_language = lang_map.get(self.source_lang_combo.currentText(), "ja")
        self.settings.target_language = lang_map.get(self.target_lang_combo.currentText(), "zh")
        
        # 保存到文件
        self.settings.save_to_file()
        
        # 更新Tesseract路径
        pytesseract.pytesseract.tesseract_cmd = self.settings.tesseract_path
        
        # 发送设置更新信号
        if hasattr(self.parent(), 'settings_updated'):
            self.parent().settings_updated.emit()
        
        QMessageBox.information(self, "成功", "设置已保存！")
        self.close()

class ScreenshotTool(QWidget):
    """主截图工具窗口"""
    
    settings_updated = pyqtSignal()
    
    def __init__(self):
        super().__init__()
        # 初始化设置
        self.settings = Settings()
        self.settings.load_from_file()
        
        # 初始化窗口位置和大小变量
        self.subwindow_x = 0
        self.subwindow_y = 0
        self.region_w = 0
        self.region_h = 0
        
        # 设置主窗口始终位于最顶层
        self.setWindowFlags(self.windowFlags() | Qt.WindowStaysOnTopHint)
        self.init_ui()
        
        # 初始化变量
        self.screenshot_windows = []
        self.region_selection_done = False
        self.screen = None
        self.full_screenshot = None
        self.selected_region = None
        self.processed_cv_image = None
        self.all_windows_data = []  # 存储所有窗口的原始图像和窗口对象
        
        # 初始化YOLO模型
        self.yolo_reg = YOLOReg(self.settings.yolo_model_path)
        
        # 设置窗口属性
        self.setWindowTitle("Windows区域截图工具")
        self.setGeometry(100, 100, 600, 200)
        
        # 应用设置
        self.apply_settings()

        # 初始化OCR处理器
        self.region_processor = RegionAndTranslator(IMAGE_PATH)
        
        self.windows_remark = 0

    def apply_settings(self):
        """应用设置"""
        # 设置窗口透明度
        self.setWindowOpacity(self.settings.window_opacity / 100.0)
        
        # 设置窗口置顶
        if self.settings.always_on_top:
            self.setWindowFlags(self.windowFlags() | Qt.WindowStaysOnTopHint)
        else:
            self.setWindowFlags(self.windowFlags() & ~Qt.WindowStaysOnTopHint)
        
        # 应用主题
        self.apply_theme()

    def apply_theme(self):
        """应用主题"""
        if self.settings.theme == "dark":
            self.setStyleSheet("""
                QWidget {
                    background-color: #2D2D30;
                    color: #E0E0E0;
                    font-size: %dpx;
                }
                QPushButton {
                    background-color: #3E3E42;
                    color: #E0E0E0;
                    border: 1px solid #555555;
                    border-radius: 4px;
                    padding: 5px;
                    min-height: 25px;
                }
                QPushButton:hover {
                    background-color: #505050;
                    border: 1px solid #777777;
                }
                QPushButton:pressed {
                    background-color: #007ACC;
                }
                QLabel {
                    color: #E0E0E0;
                }
                QLineEdit, QComboBox, QSpinBox {
                    background-color: #3E3E42;
                    color: #E0E0E0;
                    border: 1px solid #555555;
                    border-radius: 3px;
                    padding: 3px;
                }
                QTabWidget::pane {
                    border: 1px solid #555555;
                    background-color: #2D2D30;
                }
                QTabBar::tab {
                    background-color: #3E3E42;
                    color: #E0E0E0;
                    padding: 8px 16px;
                    margin-right: 2px;
                }
                QTabBar::tab:selected {
                    background-color: #007ACC;
                }
                QGroupBox {
                    color: #E0E0E0;
                    border: 1px solid #555555;
                    border-radius: 5px;
                    margin-top: 1ex;
                    padding-top: 10px;
                }
                QGroupBox::title {
                    subcontrol-origin: margin;
                    left: 10px;
                    padding: 0 5px 0 5px;
                }
            """ % self.settings.font_size)
        else:
            self.setStyleSheet("""
                QWidget {
                    background-color: #FFFFFF;
                    color: #000000;
                    font-size: %dpx;
                }
                QPushButton {
                    background-color: #F0F0F0;
                    color: #000000;
                    border: 1px solid #CCCCCC;
                    border-radius: 4px;
                    padding: 5px;
                    min-height: 25px;
                }
                QPushButton:hover {
                    background-color: #E0E0E0;
                }
                QPushButton:pressed {
                    background-color: #007ACC;
                    color: white;
                }
                QLineEdit, QComboBox, QSpinBox {
                    background-color: #FFFFFF;
                    color: #000000;
                    border: 1px solid #CCCCCC;
                    border-radius: 3px;
                    padding: 3px;
                }
            """ % self.settings.font_size)

    def runtime(func):
        """运行时间计算装饰器"""
        def wrapper(self, *args, **kwargs):
            start = time.time()
            result = func(self, *args, **kwargs)
            end = time.time()
            print(f"函数 {func.__name__} 运行时间为：{end - start:.2f}秒")
            return result
        return wrapper

    @runtime
    def template_match(self, full_img, fragment):
        """模板匹配函数"""
        res = cv2.matchTemplate(full_img, fragment, cv2.TM_CCOEFF_NORMED)
        min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(res)
        if max_val < 0.5:
            return None
        return max_loc

    def capture_screen(self):
        """捕获整个屏幕"""
        self.hide()
        time.sleep(0.5)
        print(self.isVisible())
        screenshot = ImageGrab.grab()
        screenshot_np = np.array(screenshot)
        screenshot_cv2 = cv2.cvtColor(screenshot_np, cv2.COLOR_RGB2BGR)
        cv2.imshow("Allscreen", screenshot_cv2)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        self.show()
        return screenshot_cv2

    def track(self):
        """跟踪所有窗口位置"""
        # 隐藏所有窗口
        for window_data in self.all_windows_data:
            window_data[1].hide()
        
        # 捕获当前屏幕
        all_screen = self.capture_screen()
        
        # 对每个窗口进行匹配
        for window_data in self.all_windows_data:
            image_origin = window_data[0]
            window = window_data[1]
            
            # 模板匹配
            match_location = self.template_match(all_screen, image_origin)
            if match_location is not None:
                x, y = match_location
                # 更新窗口位置
                window.setGeometry(x, y, window.width(), window.height())
                window.show()
        
        # 显示匹配结果（调试用）
        cv2.imshow("All Screen", all_screen)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    def init_ui(self):
        """初始化用户界面"""
        # 设置夜间主题样式
        self.setStyleSheet("""
            QWidget {
                background-color: #2D2D30;
                color: #E0E0E0;
            }
            QPushButton {
                background-color: #3E3E42;
                color: #E0E0E0;
                border: 1px solid #555555;
                border-radius: 4px;
                padding: 5px;
                min-height: 25px;
            }
            QPushButton:hover {
                background-color: #505050;
                border: 1px solid #777777;
            }
            QPushButton:pressed {
                background-color: #007ACC;
            }
            QLabel {
                color: #E0E0E0;
            }
        """)
        
        layout = QVBoxLayout()
        btn_layout = QVBoxLayout()
        
        # 创建按钮
        self.btn_select = QPushButton("==  手动选择区域  ==")
        self.btn_select.clicked.connect(self.select_box_manually)

        self.btn_yolo = QPushButton("==  YOLO自动检测  ==")
        self.btn_yolo.clicked.connect(self.predict_all)

        self.btn_track = QPushButton("跟踪窗口位置")
        self.btn_track.clicked.connect(self.track)

        self.btn_setting = QPushButton("==  设置  ==")
        self.btn_setting.clicked.connect(self.show_settings)

        self.btn_close_winds = QPushButton("关闭所有窗口")
        self.btn_close_winds.clicked.connect(self.close_all_windows)
    
        btn_layout.addWidget(self.btn_select)
        btn_layout.addWidget(self.btn_yolo)
        btn_layout.addWidget(self.btn_track)
        btn_layout.addWidget(self.btn_setting)
        btn_layout.addWidget(self.btn_close_winds)
        
        layout.addLayout(btn_layout)
        self.setLayout(layout)
    def init_ui(self):
        """初始化用户界面"""
        self.apply_theme()
        
        layout = QVBoxLayout()
        btn_layout = QVBoxLayout()
        
        # 创建按钮
        self.btn_select = QPushButton("==  手动选择区域  ==")
        self.btn_select.clicked.connect(self.select_box_manually)

        self.btn_yolo = QPushButton("==  YOLO自动检测  ==")
        self.btn_yolo.clicked.connect(self.predict_all)

        self.btn_track = QPushButton("跟踪窗口位置")
        self.btn_track.clicked.connect(self.track)

        self.btn_setting = QPushButton("==  设置  ==")
        self.btn_setting.clicked.connect(self.show_settings)

        self.btn_close_winds = QPushButton("关闭所有窗口")
        self.btn_close_winds.clicked.connect(self.close_all_windows)
    
        btn_layout.addWidget(self.btn_select)
        btn_layout.addWidget(self.btn_yolo)
        btn_layout.addWidget(self.btn_track)
        btn_layout.addWidget(self.btn_setting)
        btn_layout.addWidget(self.btn_close_winds)
        
        layout.addLayout(btn_layout)
        self.setLayout(layout)

    def show_settings(self):
        """显示设置窗口"""
        self.settings_window = SettingsWindow(self, self.settings)
        print("show settings window")
        self.settings_window.show()
        # 保持窗口引用，防止被垃圾回收
        self.settings_window.setWindowModality(Qt.ApplicationModal)
        self.settings_window.raise_()  # 确保窗口置顶
        self.settings_window.activateWindow()  # 激活窗口
    
    def close_all_windows(self):
        """关闭所有窗口"""
        for window_data in self.all_windows_data:
            window_data[1].close()
        self.all_windows_data.clear()

    def predict_all(self):
            """使用YOLO预测所有文本区域"""
            result = self.yolo_reg.predict_all()[0]
            print(f"检测到 {len(result.boxes)} 个文本区域")
            
            count = 1000
            self.hide()
            for box in result.boxes:
                print(f"处理第 {count - 999} 个区域")
                count += 1
                xyxy = box.xyxy[0].tolist()
                print(f"区域坐标: {xyxy}")
                x1, y1, x2, y2 = map(int, xyxy)
                self.select_box_manually(auto_select=True, x_left=x1, y_top=y1, x_right=x2, y_bottom=y2)
            self.show()

    def select_box_manually(self, auto_select=False, x_left=0, y_top=0, x_right=0, y_bottom=0):
        """选择文本区域（手动或自动）"""
        if not auto_select:
            # 手动选择模式
            self.region_selection_done = False
            self.capture_fullscreen()
            self.select_region()
            
            # 等待区域选择完成
            while not self.region_selection_done:
                QApplication.processEvents()
            
            self.crop_selected_region()
            time.sleep(0.5)
            self.show()
            cv_img = self.process_and_return_opencv()
        else:
            # 自动选择模式（YOLO检测）
            cv_img = None
            self.capture_fullscreen()
            cropped = self.screen.grabWindow(0, 
                    x_left, y_top, 
                    x_right - x_left, y_bottom - y_top
                )
            self.full_screenshot = cropped
            if self.full_screenshot:
                cv_img = self.qpixmap_to_cv2(self.full_screenshot)
                self.processed_cv_image = cv_img
            else:
                print("错误: 全屏截图为空")
                return
        
        # 处理图像并创建窗口
        
        processed_cv = self.region_processor.process(cv_img)
        processed_cv = cv2.resize(processed_cv, (cv_img.shape[1], cv_img.shape[0]))
        processed_cv = cv2.cvtColor(processed_cv, cv2.COLOR_BGR2GRAY)

        # 计算窗口尺寸
        if auto_select:
            width = x_right - x_left
            height = y_bottom - y_top
            window_x = x_left
            window_y = y_top
        else:
            width = self.region_w
            height = self.region_h
            window_x = self.subwindow_x
            window_y = self.subwindow_y

        # 创建QPixmap并显示窗口
        bytes_per_line = 1 * width
        qimage_processed = QImage(processed_cv.data, width, height, 
                                bytes_per_line, QImage.Format_Grayscale8)
        
        pixmap_processed = QPixmap.fromImage(qimage_processed)
        screenshot_window = ScreenshotWindow(pixmap_processed, window_x, window_y,self)
        screenshot_window.show()
        
        # 保存原始图像和窗口对象到列表
        window_data = [cv_img.copy(), screenshot_window,self.windows_remark]
        self.windows_remark+=1
        self.all_windows_data.append(window_data)
        self.screenshot_windows.append(screenshot_window)
    def close_screenshot_window(self, remark):
        """关闭指定截图窗口"""
        if remark in [i[2] for i in self.all_windows_data]:
            window = [i for i in self.all_windows_data if i[2]==remark][0]
            print(window[2])
            self.all_windows_data.remove(window)
            self.screenshot_windows.remove(window[1])
            window[1].close()
    # def translate_region(self, image_path, cv_img):
    #     """翻译指定区域"""
    #     processed_cv = self.region_processor.process(cv_img)
    #     processed_cv = cv2.resize(processed_cv, (cv_img.shape[1], cv_img.shape[0]))
    #     processed_cv = cv2.cvtColor(processed_cv, cv2.COLOR_BGR2GRAY)

    #     width = self.region_w
    #     height = self.region_h

    #     bytes_per_line = 1 * width
    #     qimage_processed = QImage(processed_cv.data, width, height, 
    #                             bytes_per_line, QImage.Format_Grayscale8)
        
    #     pixmap_processed = QPixmap.fromImage(qimage_processed)
    #     screenshot_window = ScreenshotWindow(pixmap_processed, self.subwindow_x, self.subwindow_y,self)
    #     screenshot_window.show()
    #     img_o_t[1] = screenshot_window
    #     image_origin_translated.append(img_o_t)
    #     self.screenshot_windows.append(screenshot_window)

    def capture_fullscreen(self):
        """捕获全屏"""
        self.hide()
        QApplication.processEvents()
        self.screen = QApplication.primaryScreen()
        self.full_screenshot = self.screen.grabWindow(0)
    
    def select_region(self):
        """选择区域"""
        if self.full_screenshot is None:
            return
            
        self.selector = RegionSelector(self.full_screenshot)
        self.selector.region_selected.connect(self.handle_region_selected)
        self.selector.showFullScreen()
        
    def handle_region_selected(self, region):
        """处理区域选择结果"""
        if region:
            self.selected_region = region
            self.subwindow_x = region.x()
            self.subwindow_y = region.y()
            self.region_w = region.width()
            self.region_h = region.height()
            self.region_selection_done = True
    
    def crop_selected_region(self):
        """裁剪选中区域"""
        if self.selected_region and self.full_screenshot:
            cropped = self.screen.grabWindow(0, 
                self.subwindow_x, self.subwindow_y, 
                self.region_w, self.region_h
            )
            self.full_screenshot = cropped

    #debug 版本,用于防止切屏导致的截图不准

    # def crop_selected_region(self):
    # """裁剪选中区域（从已有的全屏截图中裁剪）"""
    # if self.selected_region and self.full_screenshot:
    #     # 使用 QPixmap.copy 从已有截图中裁剪，参数为：x, y, 宽度, 高度
    #     cropped = self.full_screenshot.copy(
    #         self.subwindow_x,  # 选中区域左上角x坐标
    #         self.subwindow_y,  # 选中区域左上角y坐标
    #         self.region_w,     # 选中区域宽度
    #         self.region_h      # 选中区域高度
    #     )
    #     self.full_screenshot = cropped  # 更新为裁剪后的图像
    #     # 可选：添加debug信息
    #     print(f"[DEBUG] 裁剪区域：({self.subwindow_x}, {self.subwindow_y}, {self.region_w}, {self.region_h})")
    def process_and_return_opencv(self):
        """处理并返回OpenCV图像"""
        if self.full_screenshot:
            cv_image = self.qpixmap_to_cv2(self.full_screenshot)
            self.processed_cv_image = cv_image
            return cv_image
        return None
    
    def qpixmap_to_cv2(self, qpixmap):
        """将QPixmap转换为OpenCV格式"""
        qimage = qpixmap.toImage()
        qimage = qimage.convertToFormat(QImage.Format_RGB888)
        
        width = qimage.width()
        height = qimage.height()
        bytes_per_line = qimage.bytesPerLine()
        bytes_per_pixel = 3  # RGB格式
        
        ptr = qimage.bits()
        ptr.setsize(qimage.byteCount())
        
        arr = np.array(ptr)
        
        if bytes_per_line == width * bytes_per_pixel:
            arr = arr.reshape(height, width, bytes_per_pixel)
        else:
            # 处理行对齐问题
            temp = np.zeros((height, bytes_per_line), dtype=np.uint8)
            for y in range(height):
                start = y * bytes_per_line
                end = start + width * bytes_per_pixel
                temp[y, :width*bytes_per_pixel] = arr[start:end]
            arr = temp[:, :width*bytes_per_pixel].reshape(height, width, bytes_per_pixel)
        
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


class RegionSelector(QWidget):
    """区域选择器组件"""
    
    region_selected = pyqtSignal(QRect)
    
    def __init__(self, screenshot):
        super().__init__()
        self.setWindowFlags(Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setCursor(Qt.CrossCursor)
        self.background = screenshot
        # cv2.imshow("RegionSelector", self.background)
        # cv2.waitKey(0)
        # cv2.destroyAllWindows()
        self.start_point = QPoint()
        self.end_point = QPoint()
        self.is_drawing = False
    
    def paintEvent(self, event):
        """绘制事件"""
        painter = QPainter(self)
        painter.drawPixmap(0, 0, self.background)
        
        if self.is_drawing:
            rect = QRect(self.start_point, self.end_point)
            painter.setPen(QPen(Qt.red, 2, Qt.SolidLine))
            painter.setBrush(QColor(0, 0, 0, 120))
            painter.drawRect(0, 0, self.width(), self.height())
            painter.setBrush(Qt.transparent)
            painter.drawRect(rect)
    
    def mousePressEvent(self, event):
        """鼠标按下事件"""
        self.start_point = event.pos()
        self.end_point = event.pos()
        self.is_drawing = True
        self.update()
    
    def mouseMoveEvent(self, event):
        """鼠标移动事件"""
        if self.is_drawing:
            self.end_point = event.pos()
            self.update()
    
    def mouseReleaseEvent(self, event):
        """鼠标释放事件"""
        self.is_drawing = False
        x1 = min(self.start_point.x(), self.end_point.x())
        y1 = min(self.start_point.y(), self.end_point.y())
        x2 = max(self.start_point.x(), self.end_point.x())
        y2 = max(self.start_point.y(), self.end_point.y())
        
        # 确保选择区域足够大
        if (x2 - x1) > 10 and (y2 - y1) > 10:
            self.region_selected.emit(QRect(x1, y1, x2 - x1, y2 - y1))
       
        self.close()


class DeepSeekAPI:
    """DeepSeek API封装类"""
    
    def __init__(self, api_key=None, api_base=None, timeout=30):
        self.api_key = api_key or os.getenv("DEEPSEEK_API_KEY")
        self.api_base = api_base or "https://api.deepseek.com/v1"
        self.timeout = timeout
        
        if not self.api_key:
            raise ValueError("API密钥未设置")
        
        self.headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }
    
    def generate_text(self, messages, model="deepseek-chat", max_tokens=1024, temperature=0.7):
        """生成文本（翻译）"""
        endpoint = f"{self.api_base}/chat/completions"
        payload = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature
        }
        
        try:
            response = requests.post(
                endpoint,
                headers=self.headers,
                json=payload,
                timeout=self.timeout
            )
            response.raise_for_status()
            data = response.json()
            content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
            return {"success": True, "content": content, "raw_data": data}
        except Exception as e:
            return {"success": False, "error": f"API调用失败: {str(e)}"}


class RegionAndTranslator:
    """区域检测和翻译处理器"""
    
    def __init__(self, image_path):
        self.image_path = image_path
        
        # 配置离线模式
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["CURL_CA_BUNDLE"] = ""
        os.environ["REQUESTS_CA_BUNDLE"] = ""

        # 初始化MangaOCR
        local_model_path = r"C:\Users\17396\.cache\huggingface\hub\models--kha-white--manga-ocr-base\snapshots\aa6573bd10b0d446cbf622e29c3e084914df9741"
        self.mocr = MangaOcr(pretrained_model_name_or_path=local_model_path)

    def show_image(self, image, name="image"):
        """显示图像（调试用）"""
        cv2.imshow(name, image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    def detect_text_boxes(self, image):
        """检测文本区域"""
        image_with_boxes = image.copy()
        processing_type = BLANK
        
        # 转换为灰度图并进行二值化
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        ret, thresh = cv2.threshold(gray, 125, 255, cv2.THRESH_BINARY)
        img_blank = np.full_like(thresh, 255, dtype=np.uint8)
        
        # 自适应阈值处理
        thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                      cv2.THRESH_BINARY, 11, 2)
        
        return image, thresh, img_blank, processing_type

    def put_text_in_rectangle(self, img_cv2, text, rect, font_path="simhei.ttf", processing_type=BLANK):
        """在矩形区域中添加文本"""
        text_color = (0, 0, 0)
        if processing_type == GAUSSIAN:
            text_color = (0, 0, 0)

        img_pil = Image.fromarray(cv2.cvtColor(img_cv2, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img_pil)
        x, y, w, h = rect

        # 文本换行处理
        words_per_line = int(pow(w/h * len(text), 1/2))
        if words_per_line == 0:
            words_per_line = 1
        if len(text)>8 and words_per_line==1:
            words_per_line = 2
        text = text.replace('\n', '')
        text = ''.join(
            text[i:i+words_per_line] + '\n' 
            if i + words_per_line < len(text) 
            else text[i:] 
            for i in range(0, len(text), words_per_line )
        )

        # 加载字体
        try:
            font = ImageFont.truetype(font_path, size=30)
        except IOError:
            try:
                font = ImageFont.truetype("simhei.ttf", size=30)
            except IOError:
                try:
                    font = ImageFont.truetype("/usr/share/fonts/truetype/wqy/wqy-microhei.ttf", size=30)
                except IOError:
                    try:
                        font = ImageFont.truetype("/System/Library/Fonts/PingFang.ttc", size=30)
                    except IOError:
                        font = ImageFont.load_default()
        
        # 动态调整字体大小
        font_size = 30
        while True:
            test_font = ImageFont.truetype(font_path, font_size) if font_path else font
            try:
                bbox = draw.textbbox((0, 0), text, font=test_font)
                text_width, text_height = bbox[2] - bbox[0], bbox[3] - bbox[1]
            except AttributeError:
                text_width, text_height = draw.textsize(text, font=test_font)
            
            if text_width > w * 0.9 or text_height > h * 0.9:
                font_size -= 1
                if font_size < 1:
                    break
            else:
                break
        
        font = ImageFont.truetype(font_path, font_size) if font_path else font
        
        # 计算文本位置
        try:
            bbox = draw.textbbox((0, 0), text, font=font)
            text_width, text_height = bbox[2] - bbox[0], bbox[3] - bbox[1]
        except AttributeError:
            text_width, text_height = draw.textsize(text, font=font)
        
        text_x = x + (w - text_width) // 2
        text_y = y + (h - text_height) // 2
        
        # 绘制文本
        draw.text((text_x, text_y), text, font=font, fill=text_color)
        
        # 高斯处理模式下添加背景
        if processing_type == GAUSSIAN:
            bbox = draw.textbbox((text_x, text_y), text, font=font)
            padding = 5
            bg_x = max(bbox[0] - padding, 0)
            bg_y = max(bbox[1] - padding, 0)
            bg_width = min(bbox[2] - bbox[0] + 2*padding, img_pil.width - bg_x)
            bg_height = min(bbox[3] - bbox[1] + 2*padding, img_pil.height - bg_y)
            draw.rectangle([bg_x, bg_y, bg_x + bg_width, bg_y + bg_height], fill=(255, 255, 255))
            draw.text((text_x, text_y), text, font=font, fill=text_color)

        result_img = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
        return result_img

    def extract_text_from_boxes(self, image, box, ocr_type=0):
        """从指定区域提取文本"""
        extracted_texts = []
        x, y, w, h = box
        box_image = image[y:y + h, x:x + w]
        pil_img = Image.fromarray(cv2.cvtColor(box_image, cv2.COLOR_BGR2RGB))
        
        if ocr_type == 0:
            # 使用Tesseract OCR
            text = pytesseract.image_to_string(pil_img, lang='jpn_vert')
        else:
            # 使用MangaOCR
            text = self.mocr(pil_img)

        if text.strip():
            extracted_texts.append({
                'box': (x, y, w, h),
                'text': text.strip()
            })
        return extracted_texts

    def translate_with_deepseek(self, text, source_lang='ja', target_lang='zh'):
        """使用DeepSeek API翻译文本"""
        if not text:
            return None

        system_prompt = {
            "role": "system",
            "content": f"你是一个专业的翻译工具，将{source_lang}翻译为{target_lang}，要求准确、流畅，只告诉用户翻译后的内容，其他话不要说。"
        }
        user_prompt = {
            "role": "user",
            "content": text
        }

        api = DeepSeekAPI(api_key=DEEPSEEK_API_KEY)
        response = api.generate_text(messages=[system_prompt, user_prompt])

        if response["success"]:
            return response["content"].strip()
        else:
            print(f"翻译错误: {response.get('error', '未知错误')}")
            return None

    def process(self, image):
        """处理图像：检测文本区域并翻译"""
        contours = []
        original_img, thresh, blank_img, processing_type = self.detect_text_boxes(image)
        
        # 初始化处理后的图像
        processed_img = None
        
        # 对整图进行文本提取
        full_region = (0, 0, original_img.shape[1], original_img.shape[0])
        x, y, w, h = full_region
        
        # 提取文本
        extracted_texts = self.extract_text_from_boxes(thresh, full_region, ocr_type=1)
        
        if not extracted_texts:
            print("警告: 未提取到文本")
            translated_text = "未检测到文本"
        else:
            print(f"提取到的文本: {extracted_texts}")
            translated_text = "未检测到文本"  # 默认值
            for item in extracted_texts:
                original_text = item['text']
                translated_result = self.translate_with_deepseek(original_text)
                if translated_result:
                    translated_text = translated_result
                    break  # 只翻译第一个检测到的文本

        # 在图像上添加翻译文本
        processed_img = self.put_text_in_rectangle(blank_img, translated_text, 
                                                 full_region, processing_type=processing_type)
        
        # 如果处理失败，返回原始图像
        return processed_img if processed_img is not None else original_img


class ScreenshotWindow(QMainWindow):
    """截图显示窗口"""
    
    def __init__(self, pixmap, x, y,parent=None):
        super().__init__(parent)
        # 设置子窗口无边框、置顶且不在任务栏显示
        self.setWindowFlags(Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.x = x
        self.y = y
        self.remark = parent.windows_remark
        self.parent = parent
        
        # 创建中央部件
        central_widget = QWidget()
        central_widget.setStyleSheet("background: transparent;")
        self.setCentralWidget(central_widget)
        
        # 设置布局
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)
        
        # 创建图像标签
        self.image_label = QLabel()
        self.image_label.setPixmap(pixmap)
        main_layout.addWidget(self.image_label)
        
        # 创建关闭按钮
        self.close_btn = QPushButton("×", self)
        self.close_btn.setFixedSize(20, 20)
        self.close_btn.setStyleSheet("""
            QPushButton {
                background-color: rgba(255, 50, 50, 200);
                color: white;
                border: none;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: rgba(255, 0, 0, 200);
            }
        """)
        self.close_btn.clicked.connect(self.my_close)
        self.close_btn.hide()
        
        # 设置窗口几何属性
        self.setGeometry(x, y, pixmap.width(), pixmap.height())
        self.close_btn.move(0, 0)
        
        # 启用鼠标跟踪
        self.setMouseTracking(True)
        central_widget.setMouseTracking(True)
        self.image_label.setMouseTracking(True)
    def my_close(self):
        """关闭窗口"""
        self.close()
        self.parent.close_screenshot_window(self.remark)
        
        
    def enterEvent(self, event):
        """鼠标进入事件"""
        self.close_btn.show()
        super().enterEvent(event)
    
    def leaveEvent(self, event):
        """鼠标离开事件"""
        self.close_btn.hide()
        super().leaveEvent(event)
        
    def mousePressEvent(self, event):
        """鼠标按下事件"""
        if event.button() == Qt.LeftButton:
            self.drag_position = event.globalPos() - self.frameGeometry().topLeft()
            event.accept()

    def mouseMoveEvent(self, event):
        """鼠标移动事件"""
        if event.buttons() == Qt.LeftButton and hasattr(self, 'drag_position'):
            self.move(event.globalPos() - self.drag_position)
            event.accept()

    def mouseReleaseEvent(self, event):
        """鼠标释放事件"""
        if event.button() == Qt.LeftButton and hasattr(self, 'drag_position'):
            del self.drag_position
            event.accept()


class YOLOReg:
    """YOLO区域检测器"""
    
    def __init__(self, model_path):
        self.model = YOLO(model_path)
    
    def predict_all(self):
        """预测所有文本区域"""
        print("开始预测所有文本区域...")
        img=ScreenshotTool().capture_screen()
        
        if img is None:
            print("错误: 无法获取屏幕截图")
            return
        else:
            # 显示截图（调试用）
            # cv2.imshow("Screen Capture", img)
            # cv2.waitKey(0)
            # cv2.destroyAllWindows()
            pass
        
        results = self.predict(img)
        return results
        
    def predict(self, img, confidence_threshold=0.5):
        """使用YOLO模型进行预测"""
        print("开始YOLO预测...")
        results = self.model.predict(
            source=img,
            show=False,
            save=False,
            conf=confidence_threshold
        )
        
        if len(results) == 0:
            print("警告: 未检测到文本区域")
            return

        print(f"检测到 {len(results)} 个结果")

        for i, result in enumerate(results):
            # 检查是否有检测结果
            if len(result.boxes) > 0:
                # 遍历每个检测框
                for j in range(len(result.boxes)):
                    cls = result.boxes.cls[j].item() if result.boxes.cls.shape[0] > 0 else 0
                    conf = result.boxes.conf[j].item() if result.boxes.conf.shape[0] > 0 else 0
                    xyxy = result.boxes.xyxy[j].tolist() if result.boxes.xyxy.shape[0] > 0 else [0, 0, 0, 0]
                    
                    print(f"结果 #{i+1}-{j+1}: 类别={cls}, 置信度={conf:.2f}, 坐标={[round(x,2) for x in xyxy]}")
            else:
                print(f"结果 #{i+1}: 未检测到文本区域")
        
        return results


if __name__ == "__main__":
    # 创建应用实例
    app = QApplication(sys.argv)
    
    # 启用高DPI缩放
    app.setAttribute(Qt.AA_EnableHighDpiScaling)
    app.setAttribute(Qt.AA_UseHighDpiPixmaps)
    
    # 创建并显示主工具窗口
    tool = ScreenshotTool()
    tool.show()
    
    # 运行应用
    sys.exit(app.exec_())