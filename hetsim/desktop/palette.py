"""The block palette: every block that can be added, grouped by family, each family in its colour.

Click a tile to add that block at the centre of the schematic, or drag it there to place it. The
same families colour the blocks on the schematic itself (hetsim.viewer.model.FAMILIES).
"""
from __future__ import annotations

from PySide6.QtCore import QMimeData, QPoint, QSize, Qt, Signal
from PySide6.QtGui import QDrag, QFont, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import QApplication, QGridLayout, QLabel, QScrollArea, QToolButton, QVBoxLayout, QWidget

from . import theme
from .schematic import draw_symbol
from .tracks import BH, BW

MIME = "application/x-hetsim-block"


def block_pixmap(kind: str, family: str, scale: float = 1.0) -> QPixmap:
    """A block's symbol on a transparent ground, in its family's colour."""
    pm = QPixmap(int(BW * scale), int(BH * scale))
    pm.fill(Qt.GlobalColor.transparent)
    qp = QPainter(pm)
    qp.setRenderHint(QPainter.RenderHint.Antialiasing)
    qp.scale(scale, scale)
    font = QFont()
    font.setPixelSize(11)
    draw_symbol(qp, kind, None, family, font=font)
    qp.end()
    return pm


class Tile(QToolButton):
    """One block type: a click adds it, a drag places it."""

    def __init__(self, kind: str, family: str, parent=None):
        super().__init__(parent)
        self.kind, self.family = kind, family
        self.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
        self.setIcon(QIcon(block_pixmap(kind, family)))
        self.setIconSize(QSize(46, 34))
        self.setText(kind.replace("_", " "))
        self.setToolTip(f"Add a {kind.replace('_', ' ')}: click, or drag onto the schematic")
        self.setAutoRaise(True)
        self.setFixedSize(76, 62)
        f = self.font()
        f.setPixelSize(10)
        self.setFont(f)
        self.press: QPoint | None = None

    def mousePressEvent(self, e):
        self.press = e.position().toPoint() if e.button() == Qt.MouseButton.LeftButton else None
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e):
        if self.press is None or (e.position().toPoint() - self.press).manhattanLength() < QApplication.startDragDistance():
            return super().mouseMoveEvent(e)
        self.press = None
        self.setDown(False)
        drag = QDrag(self)
        mime = QMimeData()
        mime.setData(MIME, self.kind.encode())
        drag.setMimeData(mime)
        pm = block_pixmap(self.kind, self.family)
        drag.setPixmap(pm)
        drag.setHotSpot(QPoint(pm.width() // 2, pm.height() // 2))
        drag.exec(Qt.DropAction.CopyAction)


class BlockPalette(QScrollArea):
    chosen = Signal(str)     # a tile was clicked: the block type

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setFixedWidth(184)
        self.tiles: dict[str, Tile] = {}
        self.families: list[dict] = []

    def load(self, families: list[dict]):
        """families: the model's palette, [{key, label, types}]."""
        if families == self.families:
            return
        self.families, self.tiles = families, {}
        body = QWidget()
        lay = QVBoxLayout(body)
        lay.setContentsMargins(6, 4, 6, 8)
        lay.setSpacing(2)
        for fam in families:
            head = QLabel(f"<span style='color:{theme.c('fam-' + fam['key']).name()}'>■</span> {fam['label']}")
            head.setStyleSheet("font-size: 11px; font-weight: 600; margin-top: 4px")
            lay.addWidget(head)
            grid = QGridLayout()
            grid.setContentsMargins(0, 0, 0, 0)
            grid.setSpacing(2)
            for i, kind in enumerate(fam["types"]):
                t = Tile(kind, fam["key"])
                t.clicked.connect(lambda _=False, k=kind: self.chosen.emit(k))
                grid.addWidget(t, i // 2, i % 2)
                self.tiles[kind] = t
            lay.addLayout(grid)
        lay.addStretch(1)
        self.setWidget(body)
