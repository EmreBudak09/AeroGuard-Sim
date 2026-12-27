"""High-contrast LIGHT theme stylesheet (QSS) for AeroGuard-Sim."""

from __future__ import annotations

LIGHT_STYLESHEET: str = """
QMainWindow, QWidget {
    background-color: #f4f6f9;
    color: #0f172a;
    font-family: "Segoe UI", "Inter", Arial, sans-serif;
    font-size: 13px;
}

QTabWidget::pane {
    border: 1px solid #cbd5e1;
    border-radius: 8px;
    background-color: #f4f6f9;
    top: -1px;
}

QTabBar::tab {
    background-color: #e2e8f0;
    color: #334155;
    border: 1px solid #cbd5e1;
    border-bottom: none;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    padding: 8px 20px;
    margin-right: 4px;
    font-weight: 600;
}

QTabBar::tab:selected {
    background-color: #ffffff;
    color: #0f766e;
    border-color: #cbd5e1;
}

QTabBar::tab:hover:!selected {
    background-color: #f1f5f9;
}

QGroupBox, QFrame#card {
    background-color: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 10px;
    margin-top: 10px;
    padding: 12px;
}

QGroupBox::title {
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 6px;
    color: #0f172a;
    font-weight: 700;
    font-size: 12.5px;
    background-color: #ffffff;
}

QLabel {
    background-color: transparent;
    color: #1e293b;
}

QLabel#sectionTitle {
    font-size: 15px;
    font-weight: 700;
    color: #0f172a;
}

QLabel#subLabel {
    font-size: 11.5px;
    color: #475569;
}

QLabel#valueLabel {
    font-size: 12.5px;
    font-weight: 700;
    color: #0284c7;
}

QComboBox, QSpinBox {
    background-color: #ffffff;
    color: #0f172a;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 6px 10px;
    min-height: 20px;
}

QComboBox:focus, QSpinBox:focus {
    border-color: #0284c7;
}

QDoubleSpinBox#valueSpinBox {
    background-color: #f8fafc;
    color: #0284c7;
    border: 1px solid #cbd5e1;
    border-radius: 5px;
    padding: 0px 6px 0px 6px;
    font-size: 12.5px;
    font-weight: 700;
    selection-background-color: #bae6fd;
    selection-color: #0f172a;
}

QDoubleSpinBox#valueSpinBox::up-button,
QDoubleSpinBox#valueSpinBox::down-button {
    subcontrol-origin: border;
    width: 0px;
    height: 0px;
    border: none;
    background: transparent;
}

QDoubleSpinBox#valueSpinBox:hover {
    border-color: #94a3b8;
    background-color: #f1f5f9;
}

QDoubleSpinBox#valueSpinBox:focus {
    border-color: #0284c7;
    background-color: #ffffff;
}

QDoubleSpinBox#valueSpinBox QLineEdit {
    background-color: transparent;
    color: #0284c7;
    border: none;
    padding: 0px;
    margin: 0px;
}

QComboBox::drop-down {
    border: none;
    width: 24px;
}

QSlider::groove:horizontal {
    height: 6px;
    background: #e2e8f0;
    border-radius: 3px;
}

QSlider::sub-page:horizontal {
    background: #0284c7;
    border-radius: 3px;
}

QSlider::handle:horizontal {
    background: #ffffff;
    border: 2px solid #0284c7;
    width: 16px;
    height: 16px;
    margin: -6px 0;
    border-radius: 9px;
}

QSlider::handle:horizontal:hover {
    background: #e0f2fe;
}

QPushButton {
    background-color: #ffffff;
    color: #0f172a;
    border: 1px solid #cbd5e1;
    border-radius: 7px;
    padding: 9px 14px;
    font-weight: 600;
}

QPushButton:hover {
    background-color: #f1f5f9;
    border-color: #94a3b8;
}

QPushButton:pressed {
    background-color: #e2e8f0;
}

QPushButton:disabled {
    background-color: #f1f5f9;
    color: #94a3b8;
    border-color: #e2e8f0;
}

QPushButton#primaryButton {
    background-color: #0284c7;
    color: #ffffff;
    border: 1px solid #0369a1;
    font-weight: 700;
}

QPushButton#primaryButton:hover {
    background-color: #0369a1;
}

QPushButton#primaryButton:disabled {
    background-color: #93c5fd;
    border-color: #93c5fd;
    color: #f8fafc;
}

QPushButton#secondaryButton {
    background-color: #0f766e;
    color: #ffffff;
    border: 1px solid #0d9488;
    font-weight: 600;
}

QPushButton#secondaryButton:hover {
    background-color: #115e59;
}

QPushButton#dangerButton {
    background-color: #fef2f2;
    color: #b91c1c;
    border: 1px solid #fca5a5;
}

QPushButton#dangerButton:hover {
    background-color: #fee2e2;
}

QProgressBar {
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    background-color: #e2e8f0;
    text-align: center;
    color: #0f172a;
    font-weight: 700;
    height: 18px;
}

QProgressBar::chunk {
    border-radius: 5px;
    background-color: #0284c7;
}

QTableWidget {
    background-color: #ffffff;
    alternate-background-color: #f8fafc;
    color: #0f172a;
    border: 1px solid #cbd5e1;
    border-radius: 8px;
    gridline-color: #e2e8f0;
    selection-background-color: #e0f2fe;
    selection-color: #0f172a;
}

QHeaderView::section {
    background-color: #f1f5f9;
    color: #334155;
    padding: 8px 6px;
    border: none;
    border-right: 1px solid #e2e8f0;
    border-bottom: 1px solid #cbd5e1;
    font-weight: 700;
}

QStatusBar {
    background-color: #ffffff;
    color: #334155;
    border-top: 1px solid #cbd5e1;
}
"""
