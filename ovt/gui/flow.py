"""A row of controls that wraps to the next line. A plain QHBoxLayout forces the window to be as wide as all its
buttons together (the dubbing page made the whole program 2100 px wide)."""
from PySide6.QtCore import QItemSelectionModel, QPoint, QRect, QSize, Qt
from PySide6.QtWidgets import QLayout, QTableWidget


class FlowLayout(QLayout):
    def __init__(self, spacing: int = 6):
        super().__init__()
        self._items = []
        self.setContentsMargins(0, 0, 0, 0)
        self.setSpacing(spacing)

    def addItem(self, item):
        self._items.append(item)

    def count(self):
        return len(self._items)

    def itemAt(self, i):
        return self._items[i] if 0 <= i < len(self._items) else None

    def takeAt(self, i):
        return self._items.pop(i) if 0 <= i < len(self._items) else None

    def expandingDirections(self):
        return Qt.Orientation(0)

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, width):
        return self._place(QRect(0, 0, width, 0), dry=True)

    def setGeometry(self, rect):
        super().setGeometry(rect)
        self._place(rect, dry=False)

    def sizeHint(self):
        return self.minimumSize()

    def minimumSize(self):
        size = QSize()
        for i in self._items:
            size = size.expandedTo(i.minimumSize())
        return size

    def _place(self, rect, dry):
        rtl = self.parentWidget() is not None and self.parentWidget().layoutDirection() == Qt.RightToLeft
        x, y, line = 0, 0, 0
        for item in self._items:
            if item.widget() is not None and item.widget().isHidden():
                continue
            hint = item.sizeHint()
            w = min(hint.width(), rect.width())
            if x and x + w > rect.width():
                x, y, line = 0, y + line + self.spacing(), 0
            if not dry:
                left = rect.right() + 1 - x - w if rtl else rect.x() + x
                item.setGeometry(QRect(QPoint(left, rect.y() + y), QSize(w, hint.height())))
            x += w + self.spacing()
            line = max(line, hint.height())
        return y + line


class RowTable(QTableWidget):
    """QTableWidget.selectRow() silently selects nothing in a right-to-left table whose columns are wider than the
    view (clicking a sentence on the timeline did nothing). Select through the selection model instead."""

    def selectRow(self, row: int):
        index = self.model().index(row, 0)
        if index.isValid():
            flags = QItemSelectionModel.ClearAndSelect | QItemSelectionModel.Rows
            self.selectionModel().setCurrentIndex(index, flags)
