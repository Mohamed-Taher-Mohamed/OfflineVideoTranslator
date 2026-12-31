from PySide6.QtGui import QColor, QPalette

LIGHT = dict(bg="#f3f5f9", panel="#ffffff", side="#e9edf5", text="#1b1f27", sub="#5b6475", accent="#2563eb",
             border="#d5dbe6", sel="#dbe8ff", bar="#e7ebf2")
DARK = dict(bg="#171a22", panel="#212530", side="#11131a", text="#e9ebf1", sub="#9ca5b8", accent="#3b82f6",
            border="#333a4a", sel="#2b4270", bar="#2b3040")
ROLE_COLORS = dict(green="#22a06b", red="#e5484d", amber="#e08e0b", cyan="#0e9fbc", pink="#db3f8b", violet="#8b5cf6")


def palette(theme: str) -> QPalette:
    c = DARK if theme == "dark" else LIGHT
    p = QPalette()
    for role, key in ((QPalette.Window, "bg"), (QPalette.Base, "panel"), (QPalette.AlternateBase, "bar"),
                      (QPalette.Button, "panel"), (QPalette.WindowText, "text"), (QPalette.Text, "text"),
                      (QPalette.ButtonText, "text"), (QPalette.Highlight, "sel"), (QPalette.HighlightedText, "text")):
        p.setColor(role, QColor(c[key]))
    return p


def stylesheet(theme: str) -> str:
    c = DARK if theme == "dark" else LIGHT
    css = """
    QWidget {{ background:{bg}; color:{text}; font-size:13px; }}
    QListWidget#nav {{ background:{side}; border:none; border-right:1px solid {border}; font-size:14px; padding-top:8px; }}
    QListWidget#nav::item {{ padding:10px 12px; margin:2px 8px; border-radius:8px; }}
    QListWidget#nav::item:hover {{ background:{bar}; }}
    QListWidget#nav::item:selected {{ background:{sel}; color:{text}; font-weight:bold; }}
    QLabel#pageTitle {{ font-size:18px; font-weight:bold; }}
    QTableWidget, QTextEdit, QPlainTextEdit {{ background:{panel}; border:1px solid {border}; border-radius:8px;
        gridline-color:{border}; alternate-background-color:{bar}; selection-background-color:{sel}; selection-color:{text}; }}
    QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{ background:{panel}; border:1px solid {border}; border-radius:6px;
        padding:4px 8px; min-height:20px; selection-background-color:{sel}; selection-color:{text}; }}
    QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{ border-color:{accent}; }}
    QComboBox {{ combobox-popup:0; }}
    QComboBox QAbstractItemView {{ background:{panel}; border:1px solid {accent}; padding:4px;
        selection-background-color:{sel}; selection-color:{text}; outline:0; }}
    QHeaderView::section {{ background:{bar}; border:none; padding:7px; font-weight:bold; }}
    QPushButton {{ background:{panel}; border:1px solid {border}; border-radius:7px; padding:6px 13px; }}
    QPushButton:hover {{ border-color:{accent}; }}
    QPushButton:focus {{ border-color:{accent}; }}
    QPushButton:disabled {{ color:{sub}; background:{bar}; border-color:{border}; }}
    QPushButton#primary {{ background:{accent}; color:white; border:1px solid {accent}; font-weight:bold; padding:7px 20px; }}
    QPushButton#primary:disabled {{ background:{bar}; color:{sub}; border-color:{border}; }}
    QGroupBox {{ border:1px solid {border}; border-radius:10px; margin-top:14px; padding:10px 8px 6px 8px; }}
    QGroupBox::title {{ subcontrol-origin:margin; left:14px; right:14px; padding:0 6px; color:{accent}; font-weight:bold; }}
    QProgressBar {{ border:none; border-radius:7px; text-align:center; background:{bar}; min-height:15px; }}
    QProgressBar::chunk {{ background:{accent}; border-radius:7px; }}
    QLabel#offlineOn {{ color:#22a06b; font-weight:bold; }}
    QLabel#offlineOff {{ color:#e5484d; font-weight:bold; }}
    QLabel#hint {{ color:{sub}; }}
    QListWidget#words {{ background:{panel}; border:1px solid {border}; border-radius:8px; }}
    QListWidget#words::item {{ background:{bar}; border-radius:6px; padding:4px 10px; }}
    QListWidget#words::item:selected {{ background:{accent}; color:white; }}
    QCheckBox {{ spacing:8px; }}
    QCheckBox::indicator {{ width:15px; height:15px; border:1px solid {sub}; border-radius:4px; background:{panel}; }}
    QCheckBox::indicator:checked {{ background:{accent}; border:3px solid {panel}; outline:1px solid {accent}; }}
    QCheckBox::indicator:hover {{ border-color:{accent}; }}
    QScrollBar:vertical {{ background:transparent; width:10px; margin:0; }}
    QScrollBar:horizontal {{ background:transparent; height:10px; margin:0; }}
    QScrollBar::handle {{ background:{border}; border-radius:5px; min-height:30px; min-width:30px; }}
    QScrollBar::handle:hover {{ background:{sub}; }}
    QScrollBar::add-line, QScrollBar::sub-line {{ width:0; height:0; border:none; }}
    QScrollBar::add-page, QScrollBar::sub-page {{ background:transparent; }}
    """.format(**c)
    for role, color in ROLE_COLORS.items():
        q = QColor(color)
        rgb = "%d,%d,%d" % (q.red(), q.green(), q.blue())
        css += ('QPushButton[role="%s"] {{ background: rgba(%s,38); border:1px solid rgba(%s,150); }}\n'
                'QPushButton[role="%s"]:hover {{ background: rgba(%s,80); border-color:%s; }}\n'
                'QPushButton[role="%s"]:disabled {{ background:%s; border-color:%s; color:%s; }}\n'
                % (role, rgb, rgb, role, rgb, color, role, c["bar"], c["border"], c["sub"])).replace("{{", "{").replace("}}", "}")
    return css
