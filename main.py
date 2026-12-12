import sys
import os
import sqlite3
import pickle
import time
import threading
from datetime import datetime

# Prevent Qt from crashing on some GNOME/Ubuntu setups with missing theme settings.
os.environ.setdefault("QT_QPA_PLATFORMTHEME", "generic")

import cv2
import numpy as np
import face_recognition

from PySide6.QtCore import Qt, QThread, Signal, QTimer
from PySide6.QtGui import QImage, QPixmap, QFont, QStandardItemModel, QStandardItem
from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QLineEdit,
    QComboBox,
    QFormLayout,
    QTabWidget,
    QTableView,
    QHeaderView,
    QMessageBox,
    QDialog,
    QDialogButtonBox,
    QFrame,
    QCheckBox,
    QListWidget,
    QListWidgetItem,
    QAbstractItemView,
    QSizePolicy,
)


# =============================================================================
# Configuration
# =============================================================================
DB_PATH = "ailab_visitors.db"
CAMERA_INDEX = 0
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
RECOGNITION_THRESHOLD = 0.50  # Lower is stricter. Tune between approximately 0.40–0.60.
CHECKOUT_COOLDOWN_SECONDS = 30
MIN_SESSION_MINUTES = 2
DASHBOARD_REFRESH_MS = 5000


# =============================================================================
# Theme
# =============================================================================
APP_STYLE = r"""
* {
    font-family: "Inter", "Segoe UI", "Ubuntu", sans-serif;
    font-size: 10pt;
}
QMainWindow, QWidget#appRoot {
    background: #0B1020;
    color: #E8EDF7;
}
QLabel {
    color: #E8EDF7;
    background: transparent;
}
QLabel#pageTitle {
    color: #F5F7FC;
    font-size: 22pt;
    font-weight: 700;
}
QLabel#pageSubtitle {
    color: #8E9BB5;
    font-size: 9.5pt;
}
QLabel#eyebrow {
    color: #8E9BB5;
    font-size: 8pt;
    font-weight: 700;
    letter-spacing: 1px;
}
QLabel#cardTitle {
    color: #9BA8C0;
    font-size: 9pt;
    font-weight: 600;
}
QLabel#metricValue {
    color: #F4F7FF;
    font-size: 23pt;
    font-weight: 700;
}
QLabel#mutedText {
    color: #8997B1;
    font-size: 9pt;
}
QLabel#cameraPlaceholder {
    color: #A7B2C8;
    background: #080D19;
    border: 1px dashed #34415B;
    border-radius: 14px;
    font-size: 12pt;
}
QFrame#topHeader {
    background: #10182B;
    border: 1px solid #202D46;
    border-radius: 16px;
}
QFrame#card {
    background: #111A2E;
    border: 1px solid #24314B;
    border-radius: 16px;
}
QFrame#metricCard {
    background: #111A2E;
    border: 1px solid #24314B;
    border-radius: 14px;
}
QFrame#videoFrame {
    background: #070C17;
    border: 1px solid #26344E;
    border-radius: 14px;
}
QFrame#statusStrip {
    background: #17233A;
    border: 1px solid #2B3C5C;
    border-radius: 10px;
}
QTabWidget::pane {
    border: 1px solid #24314B;
    border-radius: 14px;
    background: #0E1729;
    top: -1px;
}
QTabBar::tab {
    background: transparent;
    color: #8E9BB5;
    padding: 12px 20px;
    margin-right: 6px;
    border: 1px solid transparent;
    border-top-left-radius: 10px;
    border-top-right-radius: 10px;
    font-weight: 600;
}
QTabBar::tab:selected {
    color: #EEF2FF;
    background: #17233A;
    border: 1px solid #2B3C5C;
    border-bottom: 2px solid #8291FF;
}
QTabBar::tab:hover:!selected {
    color: #D5DDF0;
    background: #121D31;
}
QPushButton {
    color: #DDE5F5;
    background: #1A2740;
    border: 1px solid #30415F;
    border-radius: 9px;
    padding: 9px 15px;
    font-weight: 600;
}
QPushButton:hover {
    background: #223250;
    border-color: #50658F;
}
QPushButton:pressed {
    background: #142039;
}
QPushButton:disabled {
    color: #67758F;
    background: #131C2D;
    border-color: #202B40;
}
QPushButton#primaryButton {
    color: #0A1020;
    background: #91A0FF;
    border: 1px solid #A7B2FF;
}
QPushButton#primaryButton:hover {
    background: #AAB5FF;
}
QPushButton#secondaryButton {
    color: #DCE5F8;
    background: #1B2943;
}
QPushButton#dangerButton {
    color: #FFD9DF;
    background: #3A202D;
    border-color: #70404F;
}
QPushButton#dangerButton:hover {
    background: #4A2938;
}
QLineEdit, QComboBox {
    color: #E7EDF8;
    background: #0C1425;
    border: 1px solid #2A3853;
    border-radius: 9px;
    padding: 10px 12px;
    selection-background-color: #6575D9;
    min-height: 20px;
}
QLineEdit:focus, QComboBox:focus {
    border: 1px solid #8795FF;
}
QLineEdit::placeholder {
    color: #687793;
}
QComboBox::drop-down {
    border: none;
    width: 28px;
}
QComboBox QAbstractItemView {
    color: #E7EDF8;
    background: #15213A;
    border: 1px solid #354667;
    selection-background-color: #34466D;
    padding: 5px;
}
QTableView {
    color: #DCE5F4;
    background: #10192C;
    alternate-background-color: #131F35;
    border: 1px solid #24314B;
    border-radius: 10px;
    gridline-color: transparent;
    selection-background-color: #29395A;
    selection-color: #FFFFFF;
    outline: 0;
}
QTableView::item {
    padding: 8px;
    border: none;
}
QTableView::item:selected {
    background: #29395A;
}
QHeaderView::section {
    color: #9EACC5;
    background: #17243A;
    padding: 12px 9px;
    border: none;
    border-bottom: 1px solid #2A3955;
    font-size: 8.5pt;
    font-weight: 700;
}
QListWidget {
    color: #DCE5F4;
    background: transparent;
    border: none;
    outline: none;
}
QListWidget::item {
    background: #15213A;
    border: 1px solid #263753;
    border-radius: 9px;
    padding: 11px 10px;
    margin: 4px 0;
}
QListWidget::item:selected {
    background: #233454;
}
QCheckBox {
    color: #C5D0E4;
    spacing: 9px;
}
QCheckBox::indicator {
    width: 17px;
    height: 17px;
}
QCheckBox::indicator:unchecked {
    background: #0C1425;
    border: 1px solid #445574;
    border-radius: 4px;
}
QCheckBox::indicator:checked {
    background: #8796FF;
    border: 1px solid #AAB4FF;
    border-radius: 4px;
}
QDialog {
    background: #0F192B;
}
QScrollBar:vertical {
    background: #0E1729;
    width: 10px;
    margin: 2px;
}
QScrollBar::handle:vertical {
    background: #344563;
    border-radius: 5px;
    min-height: 25px;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0;
}
"""


# =============================================================================
# Database layer
# =============================================================================
class DatabaseManager:
    """Small SQLite layer shared by the UI and camera worker thread."""

    def __init__(self, db_path=DB_PATH):
        self.db_path = db_path
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(
            db_path,
            check_same_thread=False,
            timeout=10,
        )
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.execute("PRAGMA journal_mode = WAL")
        self._create_tables()

    def _create_tables(self):
        with self._lock:
            self.conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    profession TEXT,
                    reg_no TEXT,
                    branch TEXT,
                    semester TEXT,
                    encoding BLOB NOT NULL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS visits (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    check_in TEXT NOT NULL,
                    check_out TEXT,
                    FOREIGN KEY(user_id) REFERENCES users(id)
                );

                CREATE INDEX IF NOT EXISTS idx_visits_user_open
                    ON visits(user_id, check_out);
                CREATE INDEX IF NOT EXISTS idx_visits_check_in
                    ON visits(check_in);
                """
            )
            self.conn.commit()

    def add_user(self, name, profession, reg_no, branch, semester, encoding):
        blob = pickle.dumps(np.asarray(encoding, dtype=np.float64))
        with self._lock:
            cur = self.conn.execute(
                """INSERT INTO users
                   (name, profession, reg_no, branch, semester, encoding)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (name, profession, reg_no, branch, semester, blob),
            )
            self.conn.commit()
            return cur.lastrowid

    def get_all_encodings(self):
        """Return (user_id, name, encoding) tuples for face matching."""
        with self._lock:
            cur = self.conn.execute(
                "SELECT id, name, encoding FROM users ORDER BY id"
            )
            rows = cur.fetchall()

        results = []
        for user_id, name, blob in rows:
            try:
                encoding = np.asarray(pickle.loads(blob), dtype=np.float64)
                if encoding.size:
                    results.append((user_id, name, encoding))
            except (pickle.PickleError, TypeError, ValueError, EOFError):
                # Skip a damaged record rather than stopping camera recognition.
                continue
        return results

    def log_visit(self, user_id):
        """Toggle a person's visit between check-in and check-out."""
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        with self._lock:
            cur = self.conn.execute(
                """SELECT id, check_in FROM visits
                   WHERE user_id = ? AND check_out IS NULL
                   ORDER BY id DESC LIMIT 1""",
                (user_id,),
            )
            row = cur.fetchone()

            if row is None:
                self.conn.execute(
                    "INSERT INTO visits (user_id, check_in) VALUES (?, ?)",
                    (user_id, now),
                )
                self.conn.commit()
                return "check-in", now

            visit_id, check_in_str = row
            try:
                check_in_dt = datetime.strptime(check_in_str, "%Y-%m-%d %H:%M:%S")
            except (TypeError, ValueError):
                return "ignored", now

            elapsed_seconds = (datetime.now() - check_in_dt).total_seconds()
            if elapsed_seconds >= MIN_SESSION_MINUTES * 60:
                self.conn.execute(
                    "UPDATE visits SET check_out = ? WHERE id = ?",
                    (now, visit_id),
                )
                self.conn.commit()
                return "check-out", now

            return "ignored", now

    def get_history(self, search_text=""):
        sql = """SELECT u.name, u.profession, u.reg_no, u.branch, u.semester,
                        v.check_in, v.check_out
                 FROM visits v
                 JOIN users u ON v.user_id = u.id"""
        params = []
        search_text = search_text.strip()
        if search_text:
            pattern = f"%{search_text}%"
            sql += " WHERE u.name LIKE ? OR u.reg_no LIKE ? OR u.branch LIKE ?"
            params.extend([pattern, pattern, pattern])
        sql += " ORDER BY v.check_in DESC"

        with self._lock:
            return self.conn.execute(sql, params).fetchall()

    def get_dashboard_stats(self):
        """Return compact counts for the summary cards."""
        with self._lock:
            total_users = self.conn.execute(
                "SELECT COUNT(*) FROM users"
            ).fetchone()[0]
            visits_today = self.conn.execute(
                """SELECT COUNT(*) FROM visits
                   WHERE date(check_in) = date('now', 'localtime')"""
            ).fetchone()[0]
            currently_inside = self.conn.execute(
                "SELECT COUNT(*) FROM visits WHERE check_out IS NULL"
            ).fetchone()[0]
            unique_today = self.conn.execute(
                """SELECT COUNT(DISTINCT user_id) FROM visits
                   WHERE date(check_in) = date('now', 'localtime')"""
            ).fetchone()[0]

        return {
            "total_users": total_users,
            "visits_today": visits_today,
            "currently_inside": currently_inside,
            "unique_today": unique_today,
        }

    def get_recent_activity(self, limit=8):
        with self._lock:
            return self.conn.execute(
                """SELECT u.name, v.check_in, v.check_out
                   FROM visits v
                   JOIN users u ON u.id = v.user_id
                   ORDER BY v.id DESC LIMIT ?""",
                (limit,),
            ).fetchall()

    def close(self):
        with self._lock:
            try:
                self.conn.close()
            except sqlite3.Error:
                pass


# =============================================================================
# Camera and face-recognition worker
# =============================================================================
class CameraThread(QThread):
    frame_ready = Signal(QImage)
    known_face = Signal(int, str)
    unknown_face = Signal(object)
    camera_status = Signal(str, bool)  # message, is_connected

    def __init__(self, db_manager, parent=None):
        super().__init__(parent)
        self.db = db_manager
        self.running = True
        self.paused = False
        self.cap = None
        self._state_lock = threading.Lock()

        self.known_encodings = []
        self.known_ids = []
        self.known_names = []
        self.cooldown_until = {}
        self.unknown_emitted = False

    def load_encodings(self):
        records = self.db.get_all_encodings()
        self.known_ids = [record[0] for record in records]
        self.known_names = [record[1] for record in records]
        self.known_encodings = [record[2] for record in records]

    def run(self):
        try:
            self.cap = cv2.VideoCapture(CAMERA_INDEX)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

            if not self.cap.isOpened():
                self.camera_status.emit(
                    "Camera unavailable — check the connection or camera permissions.",
                    False,
                )
                return

            self.load_encodings()
            self.camera_status.emit("Camera connected", True)

            while self.running:
                ret, frame = self.cap.read()
                if not ret:
                    time.sleep(0.03)
                    continue

                with self._state_lock:
                    is_paused = self.paused

                if not is_paused:
                    self._process_frame(frame)

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                height, width, channels = rgb.shape
                bytes_per_line = channels * width
                # copy() detaches QImage from the temporary NumPy frame buffer.
                image = QImage(
                    rgb.data,
                    width,
                    height,
                    bytes_per_line,
                    QImage.Format.Format_RGB888,
                ).copy()
                self.frame_ready.emit(image)

        except Exception as exc:
            self.camera_status.emit(f"Camera error: {exc}", False)
        finally:
            if self.cap is not None:
                self.cap.release()
                self.cap = None

    def _process_frame(self, frame):
        small = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        face_locations = face_recognition.face_locations(rgb_small)
        face_encodings = face_recognition.face_encodings(
            rgb_small,
            face_locations,
        )

        unknown_found = False

        for (top, right, bottom, left), encoding in zip(
            face_locations,
            face_encodings,
        ):
            top *= 4
            right *= 4
            bottom *= 4
            left *= 4

            display_name = "Unknown visitor"
            color = (85, 90, 245)  # BGR: red/pink for unknown faces.

            if self.known_encodings:
                distances = face_recognition.face_distance(
                    self.known_encodings,
                    encoding,
                )
                best_index = int(np.argmin(distances))

                if distances[best_index] < RECOGNITION_THRESHOLD:
                    user_id = self.known_ids[best_index]
                    display_name = self.known_names[best_index]
                    color = (75, 205, 130)  # BGR: green for recognized faces.

                    now = time.time()
                    if now >= self.cooldown_until.get(user_id, 0):
                        result, _ = self.db.log_visit(user_id)
                        # Throttle repeated database calls for the same visible face.
                        self.cooldown_until[user_id] = now + CHECKOUT_COOLDOWN_SECONDS
                        if result in ("check-in", "check-out"):
                            self.known_face.emit(
                                user_id,
                                f"{display_name} · {result.replace('-', ' ').title()}",
                            )

            if display_name == "Unknown visitor":
                unknown_found = True
                if not self.unknown_emitted:
                    self.unknown_face.emit(np.asarray(encoding, dtype=np.float64))
                    self.unknown_emitted = True

            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            label_y = max(25, top - 12)
            cv2.putText(
                frame,
                display_name,
                (left, label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2,
                cv2.LINE_AA,
            )

        # Allow a new unknown-face prompt after the previous person leaves.
        if not unknown_found:
            self.unknown_emitted = False

    def set_paused(self, paused):
        with self._state_lock:
            self.paused = paused
            if not paused:
                self.unknown_emitted = False

    def stop(self):
        self.running = False
        self.wait(4000)


# =============================================================================
# Reusable UI helpers
# =============================================================================
def make_card(parent_layout=None, object_name="card"):
    frame = QFrame()
    frame.setObjectName(object_name)
    if parent_layout is not None:
        parent_layout.addWidget(frame)
    return frame


def make_metric_card(title, accent_text):
    card = QFrame()
    card.setObjectName("metricCard")
    layout = QVBoxLayout(card)
    layout.setContentsMargins(18, 15, 18, 15)
    layout.setSpacing(7)

    top = QHBoxLayout()
    title_label = QLabel(title.upper())
    title_label.setObjectName("cardTitle")
    accent = QLabel(accent_text)
    accent.setStyleSheet("color: #91A0FF; font-size: 9pt; font-weight: 700;")
    top.addWidget(title_label)
    top.addStretch()
    top.addWidget(accent)

    value = QLabel("0")
    value.setObjectName("metricValue")
    layout.addLayout(top)
    layout.addWidget(value)
    return card, value


def make_section_heading(title, subtitle=None):
    wrapper = QWidget()
    layout = QVBoxLayout(wrapper)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(3)
    heading = QLabel(title)
    heading.setStyleSheet("font-size: 13pt; font-weight: 700; color: #F0F4FC;")
    layout.addWidget(heading)
    if subtitle:
        sub = QLabel(subtitle)
        sub.setObjectName("mutedText")
        layout.addWidget(sub)
    return wrapper


# =============================================================================
# Enrollment dialog
# =============================================================================
class EnrollmentDialog(QDialog):
    def __init__(self, encoding, db_manager, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Add visitor profile")
        self.setMinimumWidth(470)
        self.setModal(True)
        self.encoding = encoding
        self.db = db_manager

        root = QVBoxLayout(self)
        root.setContentsMargins(26, 24, 26, 24)
        root.setSpacing(16)

        eyebrow = QLabel("NEW PROFILE")
        eyebrow.setObjectName("eyebrow")
        title = QLabel("Enroll this visitor")
        title.setStyleSheet("font-size: 20pt; font-weight: 700; color: #F4F7FF;")
        description = QLabel(
            "Add the visitor's details to enable recognition on future lab visits."
        )
        description.setObjectName("mutedText")
        description.setWordWrap(True)
        root.addWidget(eyebrow)
        root.addWidget(title)
        root.addWidget(description)

        form = QFormLayout()
        form.setSpacing(13)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)

        self.name_input = QLineEdit()
        self.name_input.setPlaceholderText("Enter full name")

        self.profession_combo = QComboBox()
        self.profession_combo.addItems(
            ["Student", "Professor", "Lab Assistant", "Other"]
        )

        self.reg_input = QLineEdit()
        self.reg_input.setPlaceholderText("e.g. 2301CSEAI001")

        self.branch_input = QLineEdit()
        self.branch_input.setPlaceholderText("e.g. CSE (AI)")

        self.semester_combo = QComboBox()
        self.semester_combo.addItems([str(number) for number in range(1, 9)])

        self.reg_label = QLabel("Registration number")
        self.semester_label = QLabel("Semester")

        form.addRow("Full name", self.name_input)
        form.addRow("Profession", self.profession_combo)
        form.addRow(self.reg_label, self.reg_input)
        form.addRow("Branch / department", self.branch_input)
        form.addRow(self.semester_label, self.semester_combo)
        root.addLayout(form)

        self.consent_check = QCheckBox(
            "I confirm the visitor has been informed and has agreed to biometric enrollment."
        )
        root.addWidget(self.consent_check)

        note = QLabel(
            "The face encoding is stored in the local SQLite database on this device."
        )
        note.setObjectName("mutedText")
        note.setWordWrap(True)
        root.addWidget(note)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save
            | QDialogButtonBox.StandardButton.Cancel
        )
        save_button = buttons.button(QDialogButtonBox.StandardButton.Save)
        save_button.setText("Save profile")
        save_button.setObjectName("primaryButton")
        buttons.accepted.connect(self._save)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

        self.profession_combo.currentTextChanged.connect(
            self._on_profession_change
        )
        self._on_profession_change(self.profession_combo.currentText())
        self.name_input.setFocus()

    def _on_profession_change(self, profession):
        is_student = profession == "Student"
        self.reg_label.setVisible(is_student)
        self.reg_input.setVisible(is_student)
        self.semester_label.setVisible(is_student)
        self.semester_combo.setVisible(is_student)

    def _save(self):
        name = self.name_input.text().strip()
        if not name:
            QMessageBox.warning(self, "Name required", "Please enter the visitor's name.")
            self.name_input.setFocus()
            return

        if not self.consent_check.isChecked():
            QMessageBox.warning(
                self,
                "Consent required",
                "Please confirm that the visitor has been informed and has agreed to biometric enrollment.",
            )
            return

        profession = self.profession_combo.currentText()
        reg_no = self.reg_input.text().strip() if profession == "Student" else None
        semester = self.semester_combo.currentText() if profession == "Student" else None
        branch = self.branch_input.text().strip() or None

        try:
            self.db.add_user(
                name,
                profession,
                reg_no or None,
                branch,
                semester,
                self.encoding,
            )
        except sqlite3.Error as exc:
            QMessageBox.critical(
                self,
                "Could not save profile",
                f"The visitor profile could not be saved.\n\n{exc}",
            )
            return

        self.accept()


# =============================================================================
# Main application window
# =============================================================================
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AIlab · Visitor Intelligence")
        self.resize(1420, 900)
        self.setMinimumSize(1120, 720)

        self.db = DatabaseManager()
        self.camera_thread = None
        self.enrollment_open = False
        self.recognition_paused = False

        self._build_ui()
        self._refresh_dashboard()
        self._refresh_activity()
        self._start_camera()

        self.refresh_timer = QTimer(self)
        self.refresh_timer.timeout.connect(self._refresh_dashboard)
        self.refresh_timer.timeout.connect(self._refresh_activity)
        self.refresh_timer.start(DASHBOARD_REFRESH_MS)

    def _build_ui(self):
        root = QWidget()
        root.setObjectName("appRoot")
        self.setCentralWidget(root)

        main_layout = QVBoxLayout(root)
        main_layout.setContentsMargins(28, 22, 28, 20)
        main_layout.setSpacing(18)

        main_layout.addWidget(self._build_header())
        main_layout.addLayout(self._build_summary_row())

        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.tabs.addTab(self._build_live_tab(), "  Live monitor  ")
        self.tabs.addTab(self._build_history_tab(), "  Visit history  ")
        self.tabs.currentChanged.connect(self._on_tab_changed)
        main_layout.addWidget(self.tabs, 1)

        footer = QHBoxLayout()
        footer_label = QLabel("AILAB VISITOR INTELLIGENCE  ·  LOCAL DATABASE")
        footer_label.setObjectName("eyebrow")
        footer.addWidget(footer_label)
        footer.addStretch()
        self.footer_status = QLabel("Ready")
        self.footer_status.setObjectName("mutedText")
        footer.addWidget(self.footer_status)
        main_layout.addLayout(footer)

    def _build_header(self):
        header = QFrame()
        header.setObjectName("topHeader")
        layout = QHBoxLayout(header)
        layout.setContentsMargins(22, 17, 22, 17)
        layout.setSpacing(16)

        brand_mark = QLabel("AI")
        brand_mark.setAlignment(Qt.AlignmentFlag.AlignCenter)
        brand_mark.setFixedSize(48, 48)
        brand_mark.setStyleSheet(
            "background: #8291FF; color: #0B1020; border-radius: 14px;"
            "font-size: 16pt; font-weight: 800;"
        )

        title_column = QVBoxLayout()
        title_column.setSpacing(2)
        title = QLabel("Visitor Intelligence")
        title.setObjectName("pageTitle")
        subtitle = QLabel("AI-powered lab entry and visit management")
        subtitle.setObjectName("pageSubtitle")
        title_column.addWidget(title)
        title_column.addWidget(subtitle)

        layout.addWidget(brand_mark)
        layout.addLayout(title_column)
        layout.addStretch()

        status_column = QVBoxLayout()
        status_column.setSpacing(5)
        status_caption = QLabel("CAMERA STATUS")
        status_caption.setObjectName("eyebrow")
        self.camera_status_label = QLabel("Connecting…")
        self.camera_status_label.setStyleSheet(
            "color: #F6D58A; font-weight: 700; font-size: 9pt;"
        )
        status_column.addWidget(status_caption, alignment=Qt.AlignmentFlag.AlignRight)
        status_column.addWidget(
            self.camera_status_label,
            alignment=Qt.AlignmentFlag.AlignRight,
        )
        layout.addLayout(status_column)
        return header

    def _build_summary_row(self):
        row = QHBoxLayout()
        row.setSpacing(14)

        card, self.total_users_value = make_metric_card("Enrolled people", "PEOPLE")
        row.addWidget(card)
        card, self.visits_today_value = make_metric_card("Visits today", "TODAY")
        row.addWidget(card)
        card, self.inside_value = make_metric_card("Currently inside", "LIVE")
        row.addWidget(card)
        card, self.unique_today_value = make_metric_card("Unique visitors", "TODAY")
        row.addWidget(card)
        return row

    def _build_live_tab(self):
        page = QWidget()
        outer = QVBoxLayout(page)
        outer.setContentsMargins(17, 17, 17, 17)
        outer.setSpacing(14)

        intro = QHBoxLayout()
        intro.addWidget(
            make_section_heading(
                "Live recognition",
                "Monitor the lab entrance and review recent visitor activity.",
            )
        )
        intro.addStretch()

        self.pause_button = QPushButton("Pause recognition")
        self.pause_button.setObjectName("secondaryButton")
        self.pause_button.clicked.connect(self._toggle_recognition)
        intro.addWidget(self.pause_button, alignment=Qt.AlignmentFlag.AlignVCenter)
        outer.addLayout(intro)

        content = QHBoxLayout()
        content.setSpacing(15)

        # Camera card
        camera_card = QFrame()
        camera_card.setObjectName("card")
        camera_layout = QVBoxLayout(camera_card)
        camera_layout.setContentsMargins(16, 15, 16, 15)
        camera_layout.setSpacing(12)

        camera_heading = QHBoxLayout()
        camera_title = QLabel("Entrance camera")
        camera_title.setStyleSheet("font-size: 12pt; font-weight: 700;")
        self.camera_badge = QLabel("●  CONNECTING")
        self.camera_badge.setStyleSheet(
            "color: #F6D58A; font-size: 8pt; font-weight: 700;"
        )
        camera_heading.addWidget(camera_title)
        camera_heading.addStretch()
        camera_heading.addWidget(self.camera_badge)
        camera_layout.addLayout(camera_heading)

        video_frame = QFrame()
        video_frame.setObjectName("videoFrame")
        video_frame_layout = QVBoxLayout(video_frame)
        video_frame_layout.setContentsMargins(5, 5, 5, 5)

        self.video_label = QLabel(
            "Starting camera…\n\nMake sure your webcam is connected."
        )
        self.video_label.setObjectName("cameraPlaceholder")
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setMinimumSize(580, 430)
        self.video_label.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding,
        )
        video_frame_layout.addWidget(self.video_label)
        camera_layout.addWidget(video_frame, 1)

        camera_bottom = QHBoxLayout()
        self.recognition_status = QLabel("Waiting for camera feed…")
        self.recognition_status.setObjectName("mutedText")
        camera_bottom.addWidget(self.recognition_status)
        camera_bottom.addStretch()
        resolution = QLabel("LIVE FEED")
        resolution.setObjectName("eyebrow")
        camera_bottom.addWidget(resolution)
        camera_layout.addLayout(camera_bottom)

        content.addWidget(camera_card, 7)

        # Right column
        side_column = QVBoxLayout()
        side_column.setSpacing(14)

        status_card = QFrame()
        status_card.setObjectName("card")
        status_layout = QVBoxLayout(status_card)
        status_layout.setContentsMargins(18, 17, 18, 17)
        status_layout.setSpacing(10)

        status_layout.addWidget(make_section_heading("Recognition status"))
        self.status_headline = QLabel("System is ready")
        self.status_headline.setStyleSheet(
            "font-size: 15pt; font-weight: 700; color: #F2F5FD;"
        )
        self.status_detail = QLabel(
            "A recognized visitor will be checked in or checked out automatically."
        )
        self.status_detail.setObjectName("mutedText")
        self.status_detail.setWordWrap(True)
        status_layout.addWidget(self.status_headline)
        status_layout.addWidget(self.status_detail)

        status_strip = QFrame()
        status_strip.setObjectName("statusStrip")
        strip_layout = QHBoxLayout(status_strip)
        strip_layout.setContentsMargins(12, 10, 12, 10)
        strip_layout.setSpacing(8)
        dot = QLabel("●")
        dot.setStyleSheet("color: #60D6A0; font-size: 10pt;")
        strip_text = QLabel("Recognition runs locally on this device")
        strip_text.setStyleSheet("color: #B8C6DE; font-size: 8.5pt;")
        strip_layout.addWidget(dot)
        strip_layout.addWidget(strip_text)
        status_layout.addWidget(status_strip)
        side_column.addWidget(status_card)

        activity_card = QFrame()
        activity_card.setObjectName("card")
        activity_layout = QVBoxLayout(activity_card)
        activity_layout.setContentsMargins(18, 17, 18, 15)
        activity_layout.setSpacing(10)

        activity_top = QHBoxLayout()
        activity_top.addWidget(make_section_heading("Recent activity"))
        activity_top.addStretch()
        refresh_activity_button = QPushButton("Refresh")
        refresh_activity_button.setObjectName("secondaryButton")
        refresh_activity_button.setFixedHeight(32)
        refresh_activity_button.clicked.connect(self._refresh_activity)
        activity_top.addWidget(refresh_activity_button)
        activity_layout.addLayout(activity_top)

        self.activity_list = QListWidget()
        self.activity_list.setMinimumHeight(210)
        self.activity_list.setSpacing(2)
        activity_layout.addWidget(self.activity_list, 1)
        side_column.addWidget(activity_card, 1)

        content.addLayout(side_column, 4)
        outer.addLayout(content, 1)
        return page

    def _build_history_tab(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(17, 17, 17, 17)
        layout.setSpacing(14)

        top = QHBoxLayout()
        top.addWidget(
            make_section_heading(
                "Visit history",
                "A searchable record of visitor check-ins and check-outs.",
            )
        )
        top.addStretch()

        self.history_search = QLineEdit()
        self.history_search.setPlaceholderText("Search name, registration no. or branch…")
        self.history_search.setFixedWidth(330)
        self.history_search.textChanged.connect(self.refresh_history)
        top.addWidget(self.history_search)

        refresh_button = QPushButton("↻  Refresh")
        refresh_button.setObjectName("secondaryButton")
        refresh_button.clicked.connect(self.refresh_history)
        top.addWidget(refresh_button)
        layout.addLayout(top)

        table_card = QFrame()
        table_card.setObjectName("card")
        table_layout = QVBoxLayout(table_card)
        table_layout.setContentsMargins(12, 12, 12, 12)

        self.history_table = QTableView()
        self.history_table.setAlternatingRowColors(True)
        self.history_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.history_table.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection
        )
        self.history_table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers
        )
        self.history_table.setShowGrid(False)
        self.history_table.verticalHeader().setVisible(False)
        self.history_table.verticalHeader().setDefaultSectionSize(43)
        self.history_table.horizontalHeader().setHighlightSections(False)
        self.history_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )
        self.history_table.setSortingEnabled(False)
        table_layout.addWidget(self.history_table)
        layout.addWidget(table_card, 1)

        self.history_count_label = QLabel("0 visit records")
        self.history_count_label.setObjectName("mutedText")
        layout.addWidget(self.history_count_label)
        self.refresh_history()
        return page

    # -------------------------------------------------------------------------
    # Dashboard refresh and activity list
    # -------------------------------------------------------------------------
    def _refresh_dashboard(self):
        try:
            stats = self.db.get_dashboard_stats()
        except sqlite3.Error as exc:
            self.footer_status.setText(f"Database issue: {exc}")
            return

        self.total_users_value.setText(str(stats["total_users"]))
        self.visits_today_value.setText(str(stats["visits_today"]))
        self.inside_value.setText(str(stats["currently_inside"]))
        self.unique_today_value.setText(str(stats["unique_today"]))
        self.footer_status.setText("Database connected · Last updated " + datetime.now().strftime("%H:%M:%S"))

    def _refresh_activity(self):
        if not hasattr(self, "activity_list"):
            return

        rows = self.db.get_recent_activity(8)
        self.activity_list.clear()

        if not rows:
            item = QListWidgetItem("No visitor activity yet.\nRecognized visits will appear here.")
            item.setForeground(Qt.GlobalColor.gray)
            self.activity_list.addItem(item)
            return

        for name, check_in, check_out in rows:
            if check_out:
                action = "Checked out"
                timestamp = check_out
                symbol = "↗"
            else:
                action = "Currently inside"
                timestamp = check_in
                symbol = "●"

            try:
                display_time = datetime.strptime(
                    timestamp,
                    "%Y-%m-%d %H:%M:%S",
                ).strftime("%d %b · %I:%M %p")
            except (TypeError, ValueError):
                display_time = timestamp or "—"

            item = QListWidgetItem(f"{symbol}  {name}\n      {action}  ·  {display_time}")
            item.setSizeHint(item.sizeHint())
            self.activity_list.addItem(item)

    def refresh_history(self):
        if not hasattr(self, "history_table"):
            return

        query = self.history_search.text() if hasattr(self, "history_search") else ""
        rows = self.db.get_history(query)

        model = QStandardItemModel(self)
        headers = [
            "NAME",
            "PROFESSION",
            "REGISTRATION NO.",
            "BRANCH",
            "SEMESTER",
            "CHECK IN",
            "CHECK OUT",
        ]
        model.setHorizontalHeaderLabels(headers)

        for row in rows:
            display_values = [str(value) if value not in (None, "") else "—" for value in row]
            items = []
            for index, value in enumerate(display_values):
                item = QStandardItem(value)
                if index == 0:
                    item.setForeground(Qt.GlobalColor.white)
                items.append(item)
            model.appendRow(items)

        self.history_table.setModel(model)
        self.history_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )
        self.history_count_label.setText(
            f"{len(rows)} visit record{'s' if len(rows) != 1 else ''}"
        )

    # -------------------------------------------------------------------------
    # Camera controls and signals
    # -------------------------------------------------------------------------
    def _start_camera(self):
        self.camera_thread = CameraThread(self.db, self)
        self.camera_thread.frame_ready.connect(self._update_frame)
        self.camera_thread.known_face.connect(self._on_known_face)
        self.camera_thread.unknown_face.connect(self._on_unknown_face)
        self.camera_thread.camera_status.connect(self._on_camera_status)
        self.camera_thread.start()

    def _update_frame(self, image):
        if self.video_label.width() <= 0 or self.video_label.height() <= 0:
            return
        pixmap = QPixmap.fromImage(image).scaled(
            self.video_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.video_label.setPixmap(pixmap)

    def _on_camera_status(self, message, connected):
        self.camera_status_label.setText(
            "●  Connected" if connected else "●  Disconnected"
        )
        self.camera_status_label.setStyleSheet(
            "color: #60D6A0; font-weight: 700; font-size: 9pt;"
            if connected
            else "color: #FF8797; font-weight: 700; font-size: 9pt;"
        )
        self.camera_badge.setText(
            "●  CAMERA LIVE" if connected else "●  CAMERA OFFLINE"
        )
        self.camera_badge.setStyleSheet(
            "color: #60D6A0; font-size: 8pt; font-weight: 700;"
            if connected
            else "color: #FF8797; font-size: 8pt; font-weight: 700;"
        )

        if not connected:
            self.video_label.setPixmap(QPixmap())
            self.video_label.setText(message)
            self.recognition_status.setText(message)
            self.status_headline.setText("Camera needs attention")
            self.status_detail.setText(message)
        else:
            self.recognition_status.setText("Camera feed is active · Waiting for a visitor")
            self.status_headline.setText("System is ready")
            self.status_detail.setText(
                "A recognized visitor will be checked in or checked out automatically."
            )

    def _on_known_face(self, user_id, message):
        self.recognition_status.setText(message)
        if "Check In" in message:
            self.status_headline.setText("Visitor checked in")
            self.status_detail.setText(message)
        elif "Check Out" in message:
            self.status_headline.setText("Visitor checked out")
            self.status_detail.setText(message)
        else:
            self.status_headline.setText("Visitor recognized")
            self.status_detail.setText(message)

        self._refresh_dashboard()
        self._refresh_activity()
        if self.tabs.currentIndex() == 1:
            self.refresh_history()

    def _on_unknown_face(self, encoding):
        if self.enrollment_open or self.camera_thread is None:
            return

        self.enrollment_open = True
        self.camera_thread.set_paused(True)
        self.recognition_status.setText("Unknown visitor detected · Enrollment required")
        self.status_headline.setText("New visitor detected")
        self.status_detail.setText(
            "Add this visitor's details to register their face for future visits."
        )

        dialog = EnrollmentDialog(encoding, self.db, self)
        result = dialog.exec()

        if result == QDialog.DialogCode.Accepted:
            self.camera_thread.load_encodings()
            self.recognition_status.setText("Profile saved · Recognition resumed")
            self.status_headline.setText("Enrollment successful")
            self.status_detail.setText(
                "The visitor has been added and can now be recognized on future visits."
            )
            self._refresh_dashboard()
            self._refresh_activity()
            self.refresh_history()
        else:
            self.recognition_status.setText("Enrollment skipped · Recognition resumed")
            self.status_headline.setText("Visitor not enrolled")
            self.status_detail.setText(
                "The unknown face was not saved. Recognition has resumed."
            )

        self.enrollment_open = False
        self.camera_thread.set_paused(False)

    def _toggle_recognition(self):
        if self.camera_thread is None:
            return

        self.recognition_paused = not self.recognition_paused
        self.camera_thread.set_paused(self.recognition_paused)

        if self.recognition_paused:
            self.pause_button.setText("Resume recognition")
            self.pause_button.setObjectName("primaryButton")
            self.pause_button.style().unpolish(self.pause_button)
            self.pause_button.style().polish(self.pause_button)
            self.recognition_status.setText("Recognition paused · Camera preview remains active")
            self.status_headline.setText("Recognition paused")
            self.status_detail.setText(
                "The camera is still showing a live preview, but faces are not being processed."
            )
        else:
            self.pause_button.setText("Pause recognition")
            self.pause_button.setObjectName("secondaryButton")
            self.pause_button.style().unpolish(self.pause_button)
            self.pause_button.style().polish(self.pause_button)
            self.recognition_status.setText("Recognition resumed · Waiting for a visitor")
            self.status_headline.setText("System is ready")
            self.status_detail.setText(
                "A recognized visitor will be checked in or checked out automatically."
            )

    def _on_tab_changed(self, index):
        if index == 1:
            self.refresh_history()

    def closeEvent(self, event):
        if hasattr(self, "refresh_timer"):
            self.refresh_timer.stop()
        if self.camera_thread is not None:
            self.camera_thread.stop()
        self.db.close()
        event.accept()


# =============================================================================
# Entry point
# =============================================================================
def main():
    app = QApplication(sys.argv)
    app.setApplicationName("AIlab Visitor Intelligence")
    app.setOrganizationName("AIlab")
    app.setStyle("Fusion")
    app.setFont(QFont("Inter", 10))
    app.setStyleSheet(APP_STYLE)

    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
