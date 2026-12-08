"""
Оболочка чата для ИИ-рецептов (без обращения к модели).

Запуск:  python recipe_chat.py
Нужен только Python 3.8+ (tkinter и sqlite3 входят в стандартную поставку).
Чаты и настройки хранятся в файле recipe_chat.db рядом со скриптом.
"""
import sqlite3
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import messagebox, simpledialog, ttk

DB_PATH = Path(__file__).with_name("recipe_chat.db")

LIGHT = dict(bg="#EEF2EC", panel="#E1E9DE", ink="#1F2A24", muted="#61705F",
             accent="#8E2A4A", on_accent="#FFFFFF", field="#F8FAF6",
             line="#CBD6C6", btn="#D5DFD1")
DARK = dict(bg="#161C18", panel="#1D2520", ink="#E4EBE2", muted="#93A290",
            accent="#D4678A", on_accent="#1A0D13", field="#212B25",
            line="#2C382F", btn="#2A352E")

FONT = "Segoe UI"


class Storage:
    """Всё, что связано с базой. Позже сюда же можно добавить настройки модели."""

    def __init__(self, path):
        self.db = sqlite3.connect(path)
        self.db.execute("PRAGMA foreign_keys = ON")
        self.db.executescript(
            """
            CREATE TABLE IF NOT EXISTS chats(
                id      INTEGER PRIMARY KEY AUTOINCREMENT,
                title   TEXT NOT NULL,
                created REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS messages(
                id      INTEGER PRIMARY KEY AUTOINCREMENT,
                chat_id INTEGER NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
                role    TEXT NOT NULL,          -- 'user' или 'assistant'
                text    TEXT NOT NULL,
                ts      REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS settings(
                key   TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            """
        )
        self.db.commit()

    # --- настройки ---
    def get_setting(self, key, default=None):
        row = self.db.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
        return row[0] if row else default

    def set_setting(self, key, value):
        self.db.execute(
            "INSERT INTO settings(key, value) VALUES(?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, str(value)),
        )
        self.db.commit()

    # --- чаты ---
    def chats(self):
        return self.db.execute("SELECT id, title FROM chats ORDER BY id DESC").fetchall()

    def create_chat(self, title="Новый чат"):
        cur = self.db.execute(
            "INSERT INTO chats(title, created) VALUES(?, ?)",
            (title, datetime.now().timestamp()),
        )
        self.db.commit()
        return cur.lastrowid

    def rename_chat(self, chat_id, title):
        self.db.execute("UPDATE chats SET title = ? WHERE id = ?", (title, chat_id))
        self.db.commit()

    def delete_chat(self, chat_id):
        self.db.execute("DELETE FROM chats WHERE id = ?", (chat_id,))
        self.db.commit()

    # --- сообщения ---
    def messages(self, chat_id):
        return self.db.execute(
            "SELECT role, text, ts FROM messages WHERE chat_id = ? ORDER BY id",
            (chat_id,),
        ).fetchall()

    def add_message(self, chat_id, role, text):
        self.db.execute(
            "INSERT INTO messages(chat_id, role, text, ts) VALUES(?, ?, ?, ?)",
            (chat_id, role, text, datetime.now().timestamp()),
        )
        self.db.commit()


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Рецепты — чаты")
        self.geometry("960x620")
        self.minsize(640, 420)

        self.store = Storage(DB_PATH)
        self.chat_ids = []
        self.current = None
        self.in_settings = False
        self.themed = []  # (виджет, роль) — чтобы перекрашивать при смене темы
        self.dark = tk.BooleanVar(value=self.store.get_setting("dark_theme", "0") == "1")

        self._build_ui()
        self.apply_theme()
        self.refresh_chats()
        if self.chat_ids:
            self.select_chat(self.chat_ids[0])
        else:
            self.show_messages()

    def _reg(self, widget, role):
        self.themed.append((widget, role))
        return widget

    # ---------- интерфейс ----------
    def _build_ui(self):
        # левая панель: список чатов и настройки
        side = self._reg(tk.Frame(self, width=260), "panel")
        side.pack(side="left", fill="y")
        side.pack_propagate(False)

        self._reg(tk.Label(side, text="Рецепты", font=(FONT, 14, "bold"), anchor="w"),
                  "panel_label").pack(fill="x", padx=14, pady=(14, 8))

        ttk.Button(side, text="⚙  Настройки", command=self.toggle_settings).pack(
            side="bottom", fill="x", padx=12, pady=12)

        self.listbox = self._reg(tk.Listbox(
            side, activestyle="none", bd=0, highlightthickness=0,
            font=(FONT, 11), exportselection=False), "list")
        self.listbox.pack(fill="both", expand=True, padx=8)
        self.listbox.bind("<<ListboxSelect>>", self.on_select)

        # правая часть
        self.main = self._reg(tk.Frame(self), "bg")
        self.main.pack(side="left", fill="both", expand=True)

        self._build_chat_view()
        self._build_settings_view()
        self.chat_view.pack(fill="both", expand=True)

    def _build_chat_view(self):
        self.chat_view = self._reg(tk.Frame(self.main), "bg")

        # шапка: слева «добавить» и «удалить», дальше название чата
        header = self._reg(tk.Frame(self.chat_view), "bg")
        header.pack(fill="x", padx=18, pady=(12, 8))
        ttk.Button(header, text="+", width=3, command=self.new_chat).pack(side="left")
        self.del_btn = ttk.Button(header, text="✕", width=3, command=self.delete_chat)
        self.del_btn.pack(side="left", padx=(6, 12))
        self.title_label = self._reg(
            tk.Label(header, text="", font=(FONT, 13, "bold"), anchor="w"), "bg_label")
        self.title_label.pack(side="left", fill="x", expand=True)
        self.title_label.bind("<Double-Button-1>", lambda e: self.rename_chat())

        body = self._reg(tk.Frame(self.chat_view), "bg")
        body.pack(fill="both", expand=True, padx=(18, 0))
        self.view = self._reg(tk.Text(
            body, wrap="word", state="disabled", bd=0, highlightthickness=0,
            font=(FONT, 11), cursor="arrow", padx=4, pady=4), "bg_text")
        scroll = ttk.Scrollbar(body, command=self.view.yview)
        self.view.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.view.pack(side="left", fill="both", expand=True)

        # ввод
        bottom = self._reg(tk.Frame(self.chat_view), "bg")
        bottom.pack(fill="x", padx=18, pady=14)
        self.input = self._reg(tk.Text(
            bottom, height=3, wrap="word", bd=0, highlightthickness=1,
            font=(FONT, 11), padx=8, pady=6), "input")
        self.input.pack(side="left", fill="x", expand=True)
        self.send_btn = ttk.Button(bottom, text="Отправить", command=self.send)
        self.send_btn.pack(side="left", padx=(10, 0), fill="y")

        self.input.bind("<Return>", self._on_enter)
        self.input.bind("<Shift-Return>", lambda e: None)  # перенос строки

    def _build_settings_view(self):
        self.settings_view = self._reg(tk.Frame(self.main), "bg")

        header = self._reg(tk.Frame(self.settings_view), "bg")
        header.pack(fill="x", padx=18, pady=(12, 8))
        ttk.Button(header, text="←  К чатам", command=self.show_chat_view).pack(side="left")
        self._reg(tk.Label(header, text="Настройки", font=(FONT, 13, "bold")),
                  "bg_label").pack(side="left", padx=14)

        box = self._reg(tk.Frame(self.settings_view), "bg")
        box.pack(fill="x", padx=22, pady=14)
        ttk.Checkbutton(box, text="Тёмная тема", variable=self.dark,
                        command=self.on_theme_toggle).pack(anchor="w")
        self._reg(tk.Label(
            box, anchor="w", justify="left",
            text="Чтобы переименовать чат, дважды щёлкните по его названию вверху."),
            "muted_label").pack(fill="x", pady=(18, 0))

    # ---------- тема ----------
    def on_theme_toggle(self):
        self.store.set_setting("dark_theme", "1" if self.dark.get() else "0")
        self.apply_theme()

    def apply_theme(self):
        p = DARK if self.dark.get() else LIGHT
        self.configure(bg=p["bg"])

        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("TButton", background=p["btn"], foreground=p["ink"],
                        bordercolor=p["line"], lightcolor=p["btn"], darkcolor=p["btn"],
                        focuscolor=p["btn"], padding=6, relief="flat")
        style.map("TButton",
                  background=[("disabled", p["panel"]), ("active", p["line"])],
                  foreground=[("disabled", p["muted"])])
        style.configure("TCheckbutton", background=p["bg"], foreground=p["ink"],
                        focuscolor=p["bg"], font=(FONT, 11))
        style.map("TCheckbutton", background=[("active", p["bg"])])
        style.configure("Vertical.TScrollbar", background=p["btn"], troughcolor=p["bg"],
                        bordercolor=p["bg"], lightcolor=p["btn"], darkcolor=p["btn"],
                        arrowcolor=p["ink"])

        for w, role in self.themed:
            if role == "bg":
                w.configure(bg=p["bg"])
            elif role == "panel":
                w.configure(bg=p["panel"])
            elif role == "bg_label":
                w.configure(bg=p["bg"], fg=p["ink"])
            elif role == "panel_label":
                w.configure(bg=p["panel"], fg=p["ink"])
            elif role == "muted_label":
                w.configure(bg=p["bg"], fg=p["muted"])
            elif role == "bg_text":
                w.configure(bg=p["bg"], fg=p["ink"])
            elif role == "list":
                w.configure(bg=p["panel"], fg=p["ink"], selectbackground=p["accent"],
                            selectforeground=p["on_accent"])
            elif role == "input":
                w.configure(bg=p["field"], fg=p["ink"], insertbackground=p["ink"],
                            highlightbackground=p["line"], highlightcolor=p["accent"])

        # «пузыри»: сообщения пользователя справа, ответы ИИ (позже) слева
        v = self.view
        v.tag_configure("user", justify="right", background=p["accent"], foreground=p["on_accent"],
                        lmargin1=200, lmargin2=200, rmargin=8, spacing1=4, spacing3=0)
        v.tag_configure("assistant", justify="left", background=p["panel"], foreground=p["ink"],
                        lmargin1=8, lmargin2=8, rmargin=200, spacing1=4, spacing3=0)
        v.tag_configure("time", justify="right", foreground=p["muted"], font=(FONT, 8),
                        rmargin=8, spacing3=10)
        v.tag_configure("hint", justify="center", foreground=p["muted"],
                        font=(FONT, 11), spacing1=120)

    # ---------- переключение экранов ----------
    def toggle_settings(self):
        if self.in_settings:
            self.show_chat_view()
        else:
            self.chat_view.pack_forget()
            self.settings_view.pack(fill="both", expand=True)
            self.in_settings = True

    def show_chat_view(self):
        if self.in_settings:
            self.settings_view.pack_forget()
            self.chat_view.pack(fill="both", expand=True)
            self.in_settings = False

    # ---------- работа со списком чатов ----------
    def refresh_chats(self):
        rows = self.store.chats()
        self.chat_ids = [r[0] for r in rows]
        self.listbox.delete(0, "end")
        for _, title in rows:
            self.listbox.insert("end", "  " + title)
        if self.current in self.chat_ids:
            idx = self.chat_ids.index(self.current)
            self.listbox.selection_set(idx)
            self.listbox.see(idx)

    def select_chat(self, chat_id):
        self.current = chat_id
        self.refresh_chats()
        self.show_messages()

    def on_select(self, _event):
        sel = self.listbox.curselection()
        if not sel:
            return
        self.show_chat_view()
        if self.chat_ids[sel[0]] != self.current:
            self.current = self.chat_ids[sel[0]]
            self.show_messages()

    def new_chat(self):
        self.select_chat(self.store.create_chat())
        self.input.focus_set()

    def rename_chat(self):
        if self.current is None:
            return
        new = simpledialog.askstring("Переименовать чат", "Название:",
                                     initialvalue=self._current_title(), parent=self)
        if new and new.strip():
            self.store.rename_chat(self.current, new.strip())
            self.refresh_chats()
            self.title_label.config(text=new.strip())

    def delete_chat(self):
        if self.current is None:
            return
        if not messagebox.askyesno("Удалить чат", f"Удалить чат «{self._current_title()}»?",
                                   parent=self):
            return
        self.store.delete_chat(self.current)
        self.current = None
        self.refresh_chats()
        if self.chat_ids:
            self.select_chat(self.chat_ids[0])
        else:
            self.show_messages()

    def _current_title(self):
        for cid, title in self.store.chats():
            if cid == self.current:
                return title
        return ""

    # ---------- сообщения ----------
    def show_messages(self):
        has_chat = self.current is not None
        state = "normal" if has_chat else "disabled"
        self.input.config(state=state)
        self.send_btn.config(state=state)
        self.del_btn.config(state=state)
        self.title_label.config(text=self._current_title() if has_chat else "Рецепты")

        self.view.config(state="normal")
        self.view.delete("1.0", "end")
        if not has_chat:
            self.view.insert("end", "Чатов пока нет.\nНажмите «+», чтобы создать первый.", "hint")
        else:
            msgs = self.store.messages(self.current)
            if not msgs:
                self.view.insert(
                    "end", "Здесь пока пусто.\nНапишите, что есть в холодильнике и есть ли аллергии.",
                    "hint")
            for role, text, ts in msgs:
                tag = "assistant" if role == "assistant" else "user"
                self.view.insert("end", f" {text} \n", tag)
                self.view.insert("end", datetime.fromtimestamp(ts).strftime("%d.%m %H:%M") + "\n",
                                 "time")
        self.view.config(state="disabled")
        self.view.see("end")

    def _on_enter(self, _event):
        self.send()
        return "break"

    def send(self):
        if self.current is None:
            return
        text = self.input.get("1.0", "end").strip()
        if not text:
            return
        first = not self.store.messages(self.current)
        self.store.add_message(self.current, "user", text)
        if first:
            title = text.replace("\n", " ")
            self.store.rename_chat(self.current,
                                   title[:32].strip() + ("…" if len(title) > 32 else ""))
        self.input.delete("1.0", "end")

        # Здесь позже появится вызов локальной модели, например:
        #   reply = generate_recipe(self.store.messages(self.current))
        #   self.store.add_message(self.current, "assistant", reply)

        self.refresh_chats()
        self.show_messages()


if __name__ == "__main__":
    App().mainloop()
