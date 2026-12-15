"""Voice Library: import (with consent), build/train, previews and job progress."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDragEnterEvent, QDropEvent
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from rvau.pipeline.consent import CONSENT_STATEMENTS
from rvau.ui.state import AppState

MEDIA_FILTER = ("Audio / video (*.wav *.mp3 *.flac *.ogg *.m4a *.aac *.opus *.wma *.mp4 *.mkv "
                "*.mov *.webm *.avi);;All files (*)")
MEDIA_EXT = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus", ".wma", ".mp4", ".mkv",
             ".mov", ".webm", ".avi"}
LANGS = [("Detect automatically", None), ("English", "en"), ("Chinese", "zh"),
         ("Japanese", "ja"), ("Korean", "ko"), ("Cantonese", "yue")]
STATE_ICON = {"ready": "●", "running": "◐", "pending": "○", "failed": "✕", "missing": "–",
              "cancelled": "–"}


def _minutes(seconds: float | None) -> str:
    s = float(seconds or 0)
    return f"{s / 60:.1f} min" if s >= 60 else f"{s:.0f} s"


class _FileDrop(QListWidget):
    """File list that accepts drag-and-drop from Explorer/Finder."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setMinimumHeight(110)
        self.setToolTip("Drop audio or video files here.")

    def dragEnterEvent(self, e: QDragEnterEvent) -> None:  # noqa: N802 - Qt API
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dragMoveEvent(self, e: Any) -> None:  # noqa: N802 - Qt API
        e.acceptProposedAction()

    def dropEvent(self, e: QDropEvent) -> None:  # noqa: N802 - Qt API
        for url in e.mimeData().urls():
            self.add_path(url.toLocalFile())

    def add_path(self, path: str) -> None:
        p = Path(path)
        if p.is_file() and p.suffix.lower() in MEDIA_EXT and path not in self.paths():
            self.addItem(path)

    def paths(self) -> list[str]:
        return [self.item(i).text() for i in range(self.count())]


class ImportDialog(QDialog):
    """Collects files, a name, the consent acknowledgement and build options."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Import a voice")
        self.setMinimumWidth(620)
        lay = QVBoxLayout(self)

        src = QGroupBox("1 · Recordings")
        s = QVBoxLayout(src)
        s.addWidget(QLabel("Add clean speech of one person: podcasts, streams, voice notes or "
                           "videos. 10+ minutes enables full RVC training; 1 minute is enough "
                           "for zero-shot and TTS."))
        self.files = _FileDrop()
        s.addWidget(self.files)
        row = QHBoxLayout()
        add, rm = QPushButton("Add files…"), QPushButton("Remove selected")
        add.clicked.connect(self._browse)
        rm.clicked.connect(lambda: [self.files.takeItem(self.files.row(i))
                                    for i in self.files.selectedItems()])
        row.addWidget(add)
        row.addWidget(rm)
        row.addStretch(1)
        s.addLayout(row)
        lay.addWidget(src)

        who = QGroupBox("2 · Whose voice is this?")
        w = QVBoxLayout(who)
        self.name = QLineEdit()
        self.name.setPlaceholderText("Voice name, e.g. “My narrator voice”")
        self.name.setMaxLength(64)
        w.addWidget(self.name)
        self.rel_self = QRadioButton("My own voice")
        self.rel_auth = QRadioButton("Someone who gave me explicit permission")
        grp = QButtonGroup(self)
        grp.addButton(self.rel_self)
        grp.addButton(self.rel_auth)
        self.rel_self.setChecked(True)
        w.addWidget(self.rel_self)
        w.addWidget(self.rel_auth)
        self.owner = QLineEdit()
        self.owner.setPlaceholderText("Their name")
        self.owner.setEnabled(False)
        w.addWidget(self.owner)
        self.statement = QLabel()
        self.statement.setWordWrap(True)
        self.statement.setObjectName("consentStatement")
        w.addWidget(self.statement)
        self.confirm = QCheckBox("I confirm the statement above is true.")
        w.addWidget(self.confirm)
        lay.addWidget(who)

        opts = QGroupBox("3 · Options")
        f = QFormLayout(opts)
        self.diarize = QCheckBox("Keep only the main speaker (needs a Hugging Face token)")
        self.diarize.setChecked(True)
        f.addRow(self.diarize)
        self.speakers = QSpinBox()
        self.speakers.setRange(0, 20)
        self.speakers.setSpecialValueText("Auto")
        f.addRow("Speakers in the recordings", self.speakers)
        enr = QHBoxLayout()
        self.enroll = QLineEdit()
        self.enroll.setPlaceholderText("Optional: a short clip of only the target speaker")
        eb = QPushButton("…")
        eb.setFixedWidth(32)
        eb.clicked.connect(self._browse_enroll)
        enr.addWidget(self.enroll)
        enr.addWidget(eb)
        f.addRow("Target speaker sample", enr)
        self.build = QCheckBox("Build the voice right after import")
        self.build.setChecked(True)
        f.addRow(self.build)
        self.rvc = QComboBox()
        self.rvc.addItem("When there is enough audio", "auto")
        self.rvc.addItem("Always", "yes")
        self.rvc.addItem("Never (zero-shot + TTS only)", "no")
        f.addRow("Train RVC model", self.rvc)
        self.epochs = QSpinBox()
        self.epochs.setRange(0, 2000)
        self.epochs.setSpecialValueText("Auto")
        f.addRow("RVC epochs", self.epochs)
        self.lang = QComboBox()
        for label, code in LANGS:
            self.lang.addItem(label, code)
        f.addRow("Spoken language", self.lang)
        lay.addWidget(opts)

        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok |
                                        QDialogButtonBox.StandardButton.Cancel)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Import")
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        lay.addWidget(self.buttons)

        for sig in (self.rel_self.toggled, self.confirm.toggled):
            sig.connect(self._validate)
        self.name.textChanged.connect(self._validate)
        self.owner.textChanged.connect(self._validate)
        self.files.model().rowsInserted.connect(self._validate)
        self.files.model().rowsRemoved.connect(self._validate)
        self.build.toggled.connect(lambda on: [x.setEnabled(on) for x in
                                               (self.rvc, self.epochs, self.lang)])
        self._validate()

    def _browse(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "Choose recordings", "", MEDIA_FILTER)
        for p in paths:
            self.files.add_path(p)
        if paths and not self.name.text():
            self.name.setText(Path(paths[0]).stem[:64])

    def _browse_enroll(self) -> None:
        p, _ = QFileDialog.getOpenFileName(self, "Target speaker sample", "", MEDIA_FILTER)
        if p:
            self.enroll.setText(p)

    def _relationship(self) -> str:
        return "self" if self.rel_self.isChecked() else "authorized"

    def _validate(self) -> None:
        rel = self._relationship()
        self.owner.setEnabled(rel == "authorized")
        self.statement.setText(f"“{CONSENT_STATEMENTS[rel]}”")  # type: ignore[index]
        ok = (self.files.count() > 0 and bool(self.name.text().strip())
              and self.confirm.isChecked()
              and (rel == "self" or bool(self.owner.text().strip())))
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(ok)

    def request(self) -> dict[str, Any]:
        return {
            "name": self.name.text().strip(), "files": self.files.paths(),
            "consent": self._relationship(), "consent_confirmed": self.confirm.isChecked(),
            "voice_owner": self.owner.text().strip() or None,
            "diarize": self.diarize.isChecked(), "num_speakers": self.speakers.value() or None,
            "enrollment_file": self.enroll.text().strip() or None,
            "build_after": self.build.isChecked(), "train_rvc": self.rvc.currentData(),
            "rvc_epochs": self.epochs.value() or None, "language": self.lang.currentData(),
        }


class BuildDialog(QDialog):
    def __init__(self, name: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Build “{name}”")
        f = QFormLayout(self)
        f.addRow(QLabel("Re-selects references, rebuilds zero-shot and TTS, and (optionally) "
                        "trains the RVC model. RVC training can take 20–90 minutes."))
        self.rvc = QComboBox()
        self.rvc.addItem("When there is enough audio", "auto")
        self.rvc.addItem("Always", "yes")
        self.rvc.addItem("Never", "no")
        f.addRow("Train RVC model", self.rvc)
        self.epochs = QSpinBox()
        self.epochs.setRange(0, 2000)
        self.epochs.setSpecialValueText("Auto")
        f.addRow("RVC epochs", self.epochs)
        self.lang = QComboBox()
        for label, code in LANGS:
            self.lang.addItem(label, code)
        f.addRow("Spoken language", self.lang)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok |
                              QDialogButtonBox.StandardButton.Cancel)
        bb.button(QDialogButtonBox.StandardButton.Ok).setText("Build")
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)

    def request(self) -> dict[str, Any]:
        return {"train_rvc": self.rvc.currentData(), "rvc_epochs": self.epochs.value() or None,
                "language": self.lang.currentData()}


class JobRow(QWidget):
    def __init__(self, job: dict[str, Any], on_cancel: Any, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 4, 6, 4)
        top = QHBoxLayout()
        self.title = QLabel()
        self.title.setObjectName("jobTitle")
        self.cancel = QPushButton("Cancel")
        self.cancel.clicked.connect(lambda: on_cancel(job["id"]))
        top.addWidget(self.title, 1)
        top.addWidget(self.cancel)
        lay.addLayout(top)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(8)
        lay.addWidget(self.bar)
        self.msg = QLabel()
        self.msg.setObjectName("hint")
        self.msg.setWordWrap(True)
        lay.addWidget(self.msg)
        self.update_job(job)

    def update_job(self, job: dict[str, Any]) -> None:
        st = job["state"]
        label = {"queued": "waiting", "running": f"{job['progress'] * 100:.0f}%",
                 "done": "done", "failed": "failed", "cancelled": "cancelled"}[st]
        self.title.setText(f"{job['title']} — {label}")
        self.bar.setValue(int(job["progress"] * 1000))
        self.msg.setText(job.get("error") or job.get("message") or job.get("stage") or "")
        self.cancel.setVisible(st in ("queued", "running"))


class LibraryView(QWidget):
    def __init__(self, state: AppState, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.state = state
        self.client = state.client
        self._player: Any = None
        self._job_items: dict[str, tuple[QListWidgetItem, JobRow]] = {}

        root = QVBoxLayout(self)
        bar = QHBoxLayout()
        imp = QPushButton("＋ Import voice…")
        imp.setObjectName("primary")
        imp.clicked.connect(self.import_voice)
        ref = QPushButton("Refresh")
        ref.clicked.connect(state.refresh_library)
        bar.addWidget(imp)
        bar.addWidget(ref)
        bar.addStretch(1)
        root.addLayout(bar)

        split = QSplitter(Qt.Orientation.Horizontal)
        self.list = QListWidget()
        self.list.setObjectName("voiceList")
        self.list.currentItemChanged.connect(lambda *_: self._show_selected())
        split.addWidget(self.list)

        detail = QWidget()
        d = QVBoxLayout(detail)
        self.d_name = QLabel("Select a voice")
        self.d_name.setObjectName("h1")
        d.addWidget(self.d_name)
        self.d_meta = QLabel()
        self.d_meta.setWordWrap(True)
        self.d_meta.setTextFormat(Qt.TextFormat.RichText)
        d.addWidget(self.d_meta)
        prev = QGroupBox("Previews")
        pv = QHBoxLayout(prev)
        self.prev_btns: dict[str, QPushButton] = {}
        for key, label in (("zero_shot", "▶ Zero-shot"), ("tts", "▶ TTS"), ("rvc", "▶ RVC")):
            b = QPushButton(label)
            b.clicked.connect(lambda _c=False, k=key: self.play_preview(k))
            pv.addWidget(b)
            self.prev_btns[key] = b
        d.addWidget(prev)
        acts = QHBoxLayout()
        self.use_btn = QPushButton("Use live")
        self.use_btn.setObjectName("primary")
        self.use_btn.clicked.connect(self.use_live)
        self.build_btn = QPushButton("Build / train…")
        self.build_btn.clicked.connect(self.build_selected)
        self.del_btn = QPushButton("Delete")
        self.del_btn.setObjectName("danger")
        self.del_btn.clicked.connect(self.delete_selected)
        for b in (self.use_btn, self.build_btn, self.del_btn):
            acts.addWidget(b)
        acts.addStretch(1)
        d.addLayout(acts)
        d.addStretch(1)
        d.addWidget(QLabel("Jobs"))
        self.jobs = QListWidget()
        self.jobs.setObjectName("jobList")
        self.jobs.setMinimumHeight(160)
        d.addWidget(self.jobs)
        split.addWidget(detail)
        split.setSizes([320, 640])
        root.addWidget(split, 1)

        state.library_changed.connect(self._fill)
        state.job.connect(self._on_job)
        self._show_selected()

    # ------------------------------------------------------------------ list
    def _fill(self, library: list[dict[str, Any]]) -> None:
        cur = self._selected_id()
        self.list.clear()
        for p in library:
            tag = {"built": {"rvc": "RVC", "seed-vc": "Zero-shot", "none": "Not ready"}.get(
                p.get("live_engine", "none"), ""), "ingested": "Imported, not built",
                "importing": "Importing…"}.get(p.get("status", ""), "")
            extras = []
            if p.get("tts_ready"):
                extras.append("TTS")
            if p.get("loaded"):
                extras.append("LIVE")
            if p.get("busy"):
                extras.append("working…")
            text = f"{p.get('name')}\n{tag}{' · ' if extras else ''}{' · '.join(extras)}"
            it = QListWidgetItem(text)
            it.setData(Qt.ItemDataRole.UserRole, p.get("id"))
            self.list.addItem(it)
            if p.get("id") == cur:
                self.list.setCurrentItem(it)
        self._show_selected()

    def _selected_id(self) -> str | None:
        it = self.list.currentItem()
        return it.data(Qt.ItemDataRole.UserRole) if it else None

    def _selected(self) -> dict[str, Any] | None:
        return self.state.profile(self._selected_id())

    def _show_selected(self) -> None:
        p = self._selected()
        has = p is not None
        for w in (self.use_btn, self.build_btn, self.del_btn):
            w.setEnabled(has and not (p or {}).get("busy"))
        if not p:
            self.d_name.setText("Select a voice" if self.list.count() else "No voices yet")
            self.d_meta.setText("Import recordings of your own voice (or of someone who gave "
                                "you permission) to create a voice." if not self.list.count()
                                else "")
            for b in self.prev_btns.values():
                b.setEnabled(False)
            return
        self.d_name.setText(str(p.get("name")))
        rows = [f"<b>Speech:</b> {_minutes(p.get('dataset_seconds'))} in "
                f"{p.get('dataset_clips', 0)} clips"]
        tts_name = "XTTS" if (p.get("tts") or {}).get("engine") == "xtts" else "GPT-SoVITS"
        for key, label in (("zero_shot", "Zero-shot (Seed-VC)"), ("rvc", "RVC model"),
                           ("tts", f"TTS ({tts_name})")):
            sec = p.get(key) or {}
            st = str(sec.get("state", "missing"))
            extra = ""
            if key == "rvc" and sec.get("epochs_trained"):
                extra = f" · {sec['epochs_trained']}/{sec.get('total_epochs')} epochs"
            if sec.get("error"):
                extra += f" · <span style='color:#f25f5c'>{sec['error']}</span>"
            rows.append(f"{STATE_ICON.get(st, '·')} <b>{label}:</b> {st}{extra}")
        c = p.get("consent") or {}
        if c:
            who = "own voice" if c.get("relationship") == "self" else \
                f"authorised by {c.get('voice_owner')}"
            rows.append(f"<b>Consent:</b> {who} ({str(c.get('acknowledged_at', ''))[:10]})")
        for w in p.get("warnings", []) or []:
            rows.append(f"<span style='color:#f5a524'>⚠ {w}</span>")
        self.d_meta.setText("<br>".join(rows))
        for key, b in self.prev_btns.items():
            b.setEnabled(bool((p.get(key) or {}).get("preview_file")))
        self.use_btn.setEnabled(p.get("status") == "built" and not p.get("busy") and
                                (p.get("live_engine") != "none" or bool(p.get("tts_ready"))))

    # ------------------------------------------------------------------ actions
    def _warn(self, title: str, msg: str) -> None:
        QMessageBox.warning(self, title, msg)

    def import_voice(self) -> None:
        dlg = ImportDialog(self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        self.client.post("/api/profiles/import", dlg.request(),
                         on_ok=lambda j: self.state.message.emit("info", f"{j['title']} started."),
                         on_err=lambda m: self._warn("Import", m))

    def build_selected(self) -> None:
        p = self._selected()
        if not p:
            return
        dlg = BuildDialog(str(p.get("name")), self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self.client.post(f"/api/profiles/{p['id']}/build", dlg.request(),
                             on_err=lambda m: self._warn("Build", m))

    def delete_selected(self) -> None:
        p = self._selected()
        if not p:
            return
        if QMessageBox.question(self, "Delete voice",
                                f"Delete “{p.get('name')}” and all its files? This cannot be "
                                "undone.") != QMessageBox.StandardButton.Yes:
            return
        self.client.delete(f"/api/profiles/{p['id']}",
                           on_err=lambda m: self._warn("Delete", m))

    def use_live(self) -> None:
        p = self._selected()
        if p:
            self.client.post("/api/live/voice", {"profile_id": p["id"]},
                             on_err=lambda m: self.state.message.emit("error", m))
            self.state.message.emit("info", f"Loading {p.get('name')}…")

    def play_preview(self, key: str) -> None:
        p = self._selected()
        rel = ((p or {}).get(key) or {}).get("preview_file")
        if not p or not rel:
            return
        try:
            from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer  # noqa: PLC0415
        except ImportError:
            self.state.message.emit("error", "Qt Multimedia is not available.")
            return
        if self._player is None:
            self._player = QMediaPlayer(self)
            self._audio_out = QAudioOutput(self)
            self._player.setAudioOutput(self._audio_out)
        self._player.stop()
        url: QUrl = self.client.url(f"/api/profiles/{p['id']}/file", path=str(rel))
        self._player.setSource(url)
        self._player.play()

    # ------------------------------------------------------------------ jobs
    def _on_job(self, job: dict[str, Any]) -> None:
        if job["id"] in self._job_items:
            _item, row = self._job_items[job["id"]]
            row.update_job(job)
            return
        row = JobRow(job, lambda jid: self.client.post(f"/api/jobs/{jid}/cancel"))
        item = QListWidgetItem()
        item.setSizeHint(row.sizeHint())
        self.jobs.insertItem(0, item)
        self.jobs.setItemWidget(item, row)
        self._job_items[job["id"]] = (item, row)
