# ==============================================================================
# PIXEL HAPTIC STUDIO — widgets.py
# Material 3 Expressive animated components (Filter Chips, Connected Button
# Groups, and Real-Time Animated Waveform Progress Indicator).
# ==============================================================================

import math
import customtkinter as ctk
from theme import M3Animator


class M3ExpressiveFilterChip(ctk.CTkButton):
    """
    M3 Expressive Filter Chip with 60-FPS shape-morphing and color transition:
    - Unselected: Squircle (corner_radius=10) in surface-container-high.
    - Selected: Full Pill (corner_radius=19) in secondary-container with checkmark.
    """

    def __init__(
        self,
        master,
        label_text: str,
        variable: ctk.BooleanVar,
        tokens: dict[str, tuple[str, str]],
        on_change=None,
        **kwargs,
    ):
        self.variable = variable
        self.label_text = label_text
        self.tokens = tokens
        self.on_change = on_change
        self._anim_after_id = None
        self._current_radius = 19.0 if self.variable.get() else 10.0

        super().__init__(
            master,
            text=self._format_text(),
            height=38,
            corner_radius=int(self._current_radius),
            border_width=1,
            font=ctk.CTkFont(family="Segoe UI Variable Text", size=12, weight="bold"),
            command=self._toggle,
            **kwargs,
        )
        self.refresh_style(animate=False)

    def _format_text(self) -> str:
        return f"✓  {self.label_text}" if self.variable.get() else self.label_text

    def _toggle(self) -> None:
        if self.cget("state") == "disabled":
            return
        self.variable.set(not self.variable.get())
        self.refresh_style(animate=True)
        if self.on_change:
            self.on_change()

    def update_tokens(self, tokens: dict[str, tuple[str, str]]) -> None:
        self.tokens = tokens
        self.refresh_style(animate=False)

    def refresh_style(self, animate: bool = False) -> None:
        if self._anim_after_id is not None:
            try:
                self.after_cancel(self._anim_after_id)
            except Exception:
                pass
            self._anim_after_id = None

        selected = self.variable.get()
        self.configure(text=self._format_text())

        target_fg = M3Animator.resolve_mode_color(
            self.tokens["md-sys-color-secondary-container"]
            if selected
            else self.tokens["md-sys-color-surface-container-high"]
        )
        target_hover = M3Animator.resolve_mode_color(
            self.tokens["md-sys-color-secondary-container-hover"]
            if selected
            else self.tokens["md-sys-color-surface-container-highest"]
        )
        target_text = M3Animator.resolve_mode_color(
            self.tokens["md-sys-color-on-secondary-container"]
            if selected
            else self.tokens["md-sys-color-on-surface-variant"]
        )
        target_border = M3Animator.resolve_mode_color(
            self.tokens["md-sys-color-primary"]
            if selected
            else self.tokens["md-sys-color-outline-variant"]
        )
        target_radius = 19.0 if selected else 10.0

        if not animate:
            self._current_radius = target_radius
            self.configure(
                corner_radius=int(target_radius),
                fg_color=target_fg,
                hover_color=target_hover,
                text_color=target_text,
                border_color=target_border,
            )
            return

        start_fg = M3Animator.resolve_mode_color(
            self.tokens["md-sys-color-surface-container-high"]
            if selected
            else self.tokens["md-sys-color-secondary-container"]
        )
        start_border = M3Animator.resolve_mode_color(
            self.tokens["md-sys-color-outline-variant"]
            if selected
            else self.tokens["md-sys-color-primary"]
        )
        start_radius = self._current_radius
        total_steps = 10

        self.configure(hover_color=target_hover, text_color=target_text)

        def _step(frame: int) -> None:
            t = M3Animator.ease_out_cubic(frame / float(total_steps))
            cur_r = start_radius + (target_radius - start_radius) * t
            self._current_radius = cur_r
            cur_fg = M3Animator.lerp_hex(start_fg, target_fg, t)
            cur_bd = M3Animator.lerp_hex(start_border, target_border, t)
            self.configure(
                corner_radius=int(round(cur_r)),
                fg_color=cur_fg,
                border_color=cur_bd,
            )
            if frame < total_steps:
                self._anim_after_id = self.after(16, lambda: _step(frame + 1))
            else:
                self._anim_after_id = None

        _step(1)


class M3ExpressiveButtonGroup(ctk.CTkFrame):
    """
    M3 Expressive Connected Button Group with 60-FPS morphing pill selection.
    """

    def __init__(
        self,
        master,
        options: list[str],
        variable: ctk.StringVar,
        tokens: dict[str, tuple[str, str]],
        command=None,
        **kwargs,
    ):
        self.options = options
        self.variable = variable
        self.tokens = tokens
        self.command = command
        self.buttons: dict[str, ctk.CTkButton] = {}
        self._previous_val = self.variable.get()
        self._anim_after_id = None

        super().__init__(
            master,
            fg_color=self.tokens["md-sys-color-surface-container-low"],
            corner_radius=20,
            border_width=1,
            border_color=self.tokens["md-sys-color-outline-variant"],
            **kwargs,
        )

        for i, opt in enumerate(options):
            self.grid_columnconfigure(i, weight=1)
            btn = ctk.CTkButton(
                self,
                text=opt,
                height=32,
                font=ctk.CTkFont(family="Segoe UI Variable Text", size=12, weight="bold"),
                command=lambda val=opt: self._select(val),
            )
            btn.grid(row=0, column=i, padx=3, pady=3, sticky="ew")
            self.buttons[opt] = btn

        self.refresh_style(animate=False)

    def _select(self, val: str) -> None:
        old_val = self.variable.get()
        if old_val == val:
            return
        self._previous_val = old_val
        self.variable.set(val)
        self.refresh_style(animate=True)
        if self.command:
            self.command(val)

    def set_state(self, state: str) -> None:
        for btn in self.buttons.values():
            btn.configure(state=state)

    def update_tokens(self, tokens: dict[str, tuple[str, str]]) -> None:
        self.tokens = tokens
        self.configure(
            fg_color=self.tokens["md-sys-color-surface-container-low"],
            border_color=self.tokens["md-sys-color-outline-variant"],
        )
        self.refresh_style(animate=False)

    def refresh_style(self, animate: bool = False) -> None:
        if self._anim_after_id is not None:
            try:
                self.after_cancel(self._anim_after_id)
            except Exception:
                pass
            self._anim_after_id = None

        current = self.variable.get()
        prev = self._previous_val

        track_bg = M3Animator.resolve_mode_color(self.tokens["md-sys-color-surface-container-low"])
        pri_bg = M3Animator.resolve_mode_color(self.tokens["md-sys-color-primary"])
        pri_hover = M3Animator.resolve_mode_color(self.tokens["md-sys-color-primary-hover"])
        on_pri = M3Animator.resolve_mode_color(self.tokens["md-sys-color-on-primary"])
        unselected_hover = M3Animator.resolve_mode_color(self.tokens["md-sys-color-surface-container-high"])
        on_surf_var = M3Animator.resolve_mode_color(self.tokens["md-sys-color-on-surface-variant"])

        for opt, btn in self.buttons.items():
            if not animate or (opt != current and opt != prev):
                if opt == current:
                    btn.configure(
                        corner_radius=16,
                        fg_color=pri_bg,
                        hover_color=pri_hover,
                        text_color=on_pri,
                    )
                else:
                    btn.configure(
                        corner_radius=8,
                        fg_color="transparent",
                        hover_color=unselected_hover,
                        text_color=on_surf_var,
                    )

        if not animate or prev == current or prev not in self.buttons or current not in self.buttons:
            return

        btn_new = self.buttons[current]
        btn_old = self.buttons[prev]
        btn_new.configure(hover_color=pri_hover, text_color=on_pri)
        btn_old.configure(hover_color=unselected_hover, text_color=on_surf_var)

        total_steps = 10

        def _step(frame: int) -> None:
            t = M3Animator.ease_out_cubic(frame / float(total_steps))
            r_new = int(round(8.0 + (16.0 - 8.0) * t))
            r_old = int(round(16.0 + (8.0 - 16.0) * t))
            c_new = M3Animator.lerp_hex(track_bg, pri_bg, t)
            c_old = M3Animator.lerp_hex(pri_bg, track_bg, t)

            btn_new.configure(corner_radius=r_new, fg_color=c_new)
            if frame < total_steps:
                btn_old.configure(corner_radius=r_old, fg_color=c_old)
                self._anim_after_id = self.after(16, lambda: _step(frame + 1))
            else:
                btn_old.configure(corner_radius=8, fg_color="transparent")
                self._anim_after_id = None

        _step(1)


class M3WaveformProgress(ctk.CTkCanvas):
    """
    M3 Expressive real-time animated sine-wave progress indicator with
    interactive micro-ripple feedback when DSP controls change.
    """

    def __init__(self, master, tokens: dict[str, tuple[str, str]], height: int = 24, **kwargs):
        super().__init__(master, height=height, highlightthickness=0, bd=0, **kwargs)
        self.tokens = tokens
        self.is_animating = False
        self.is_complete = False
        self.phase = 0.0
        self._pulse_phase = 0.0
        self.bind("<Configure>", lambda _: self._draw())

    def resolve_token(self, token_key: str) -> str:
        return M3Animator.resolve_mode_color(self.tokens[token_key])

    def update_tokens(self, tokens: dict[str, tuple[str, str]]) -> None:
        self.tokens = tokens
        self._draw()

    def pulse_feedback(self) -> None:
        if self.is_animating:
            return
        self._pulse_phase = 1.0

        def _decay() -> None:
            self._pulse_phase = max(0.0, self._pulse_phase - 0.16)
            self._draw()
            if self._pulse_phase > 0.0:
                self.after(20, _decay)

        _decay()

    def start_wave(self) -> None:
        self.is_complete = False
        if not self.is_animating:
            self.is_animating = True
            self._animate_step()

    def stop_wave(self, complete: bool = False) -> None:
        self.is_animating = False
        self.is_complete = complete
        self._draw()

    def _animate_step(self) -> None:
        if not self.is_animating:
            return
        self.phase = (self.phase + 0.28) % (2.0 * math.pi)
        self._draw()
        self.after(22, self._animate_step)

    def _draw(self) -> None:
        self.delete("all")
        w = max(10, self.winfo_width())
        h = max(10, self.winfo_height())
        mid_y = h / 2.0

        bg_hex = self.resolve_token("md-sys-color-surface-container")
        track_hex = self.resolve_token("md-sys-color-surface-container-highest")
        pri_hex = self.resolve_token("md-sys-color-primary")
        self.configure(bg=bg_hex)

        if self.is_animating:
            pts = []
            amp = (h / 2.0) - 4.0
            for x in range(4, w - 4, 3):
                pts.extend([x, mid_y + amp * math.sin((2.0 * math.pi * x / 38.0) - self.phase)])
            if len(pts) >= 4:
                self.create_line(
                    *pts,
                    fill=pri_hex,
                    width=3.5,
                    capstyle="round",
                    joinstyle="round",
                    smooth=True,
                )
        elif self.is_complete:
            self.create_line(6, mid_y, w - 6, mid_y, fill=pri_hex, width=5, capstyle="round")
        elif self._pulse_phase > 0.01:
            pts = []
            amp = ((h / 2.0) - 4.0) * self._pulse_phase
            active_color = M3Animator.lerp_hex(track_hex, pri_hex, self._pulse_phase)
            for x in range(6, w - 18, 4):
                env = math.sin(math.pi * (x / float(max(1, w))))
                pts.extend([
                    x,
                    mid_y + amp * env * math.sin((2.0 * math.pi * x / 46.0) - (self._pulse_phase * 6.0)),
                ])
            if len(pts) >= 4:
                self.create_line(*pts, fill=active_color, width=3.5, capstyle="round", smooth=True)
            self.create_oval(w - 10, mid_y - 2.5, w - 5, mid_y + 2.5, fill=pri_hex, outline="")
        else:
            self.create_line(6, mid_y, w - 18, mid_y, fill=track_hex, width=4, capstyle="round")
            self.create_oval(w - 10, mid_y - 2.5, w - 5, mid_y + 2.5, fill=pri_hex, outline="")