import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from scipy import signal


class SimuladorRLCApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Simulador Dinámico - Circuito RLC en Serie (TecNM / ITTG)")
        self.root.geometry("1220x760")
        self.root.minsize(1000, 650)

        panel_izq = ttk.Frame(root, padding=12)
        panel_izq.pack(side=tk.LEFT, fill=tk.Y)

        ttk.Label(
            panel_izq,
            text="Parámetros del Circuito RLC",
            font=("Segoe UI", 12, "bold"),
        ).pack(anchor="w", pady=(0, 10))

        self.var_R = tk.StringVar(value="100")
        self.var_L = tk.StringVar(value="10")
        self.var_C = tk.StringVar(value="1")

        self._crear_campo(panel_izq, "Resistencia R (Ω):", self.var_R)
        self._crear_campo(panel_izq, "Inductancia L (mH):", self.var_L)
        self._crear_campo(panel_izq, "Capacitancia C (µF):", self.var_C)

        btn_simular = ttk.Button(
            panel_izq, text="Actualizar Simulación", command=self.simular
        )
        btn_simular.pack(fill=tk.X, pady=(12, 6))

        ttk.Label(
            panel_izq,
            text="Casos rápidos de prueba:",
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w", pady=(10, 4))

        frame_presets = ttk.Frame(panel_izq)
        frame_presets.pack(fill=tk.X)
        ttk.Button(
            frame_presets,
            text="Subamortiguado",
            command=lambda: self._cargar_preset("100", "10", "1"),
        ).pack(fill=tk.X, pady=2)
        ttk.Button(
            frame_presets,
            text="Crítico (ζ = 1)",
            command=lambda: self._cargar_preset("200", "10", "1"),
        ).pack(fill=tk.X, pady=2)
        ttk.Button(
            frame_presets,
            text="Sobreamortiguado",
            command=lambda: self._cargar_preset("400", "10", "1"),
        ).pack(fill=tk.X, pady=2)

        ttk.Label(
            panel_izq,
            text="Resultados Analíticos:",
            font=("Segoe UI", 10, "bold"),
        ).pack(anchor="w", pady=(14, 4))

        self.txt_resultados = tk.Text(
            panel_izq,
            width=36,
            height=22,
            font=("Consolas", 9),
            bg="#f8fafc",
            relief=tk.SOLID,
            borderwidth=1,
        )
        self.txt_resultados.pack(fill=tk.BOTH, expand=True)

        panel_der = ttk.Frame(root, padding=8)
        panel_der.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self.fig = plt.Figure(figsize=(9, 7), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, master=panel_der)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self.simular()

    def _crear_campo(self, parent, etiqueta, variable):
        frame = ttk.Frame(parent)
        frame.pack(fill=tk.X, pady=4)
        ttk.Label(frame, text=etiqueta, width=22).pack(side=tk.LEFT)
        entry = ttk.Entry(frame, textvariable=variable, width=12)
        entry.pack(side=tk.RIGHT)
        entry.bind("<Return>", lambda event: self.simular())

    def _cargar_preset(self, r, l, c):
        self.var_R.set(r)
        self.var_L.set(l)
        self.var_C.set(c)
        self.simular()

    def simular(self):
        try:
            R = float(self.var_R.get())
            L_mH = float(self.var_L.get())
            C_uF = float(self.var_C.get())

            if R < 0 or L_mH <= 0 or C_uF <= 0:
                messagebox.showerror(
                    "Valores inválidos",
                    "R debe ser >= 0, mientras que L y C deben ser mayores que 0.",
                )
                return
        except ValueError:
            messagebox.showerror(
                "Error de formato",
                "Por favor ingresa únicamente valores numéricos válidos.",
            )
            return

        L = L_mH * 1e-3
        C = C_uF * 1e-6

        num = [1.0]
        den = [L * C, R * C, 1.0]
        sys = signal.TransferFunction(num, den)

        wn = 1.0 / np.sqrt(L * C)
        zeta = (R / 2.0) * np.sqrt(C / L)
        polos = np.roots(den)

        if zeta < 1.0 - 1e-6:
            tipo = "Subamortiguado (0 < ζ < 1)"
            wd = wn * np.sqrt(1 - zeta**2)
            mp = np.exp(-np.pi * zeta / np.sqrt(1 - zeta**2)) * 100
            tp = np.pi / wd
            ts = 4.0 / (zeta * wn) if zeta > 0 else np.inf
        elif abs(zeta - 1.0) <= 1e-6:
            tipo = "Críticamente Amortiguado (ζ = 1)"
            wd = 0.0
            mp = 0.0
            tp = np.inf
            ts = 4.0 / wn
        else:
            tipo = "Sobreamortiguado (ζ > 1)"
            wd = 0.0
            mp = 0.0
            tp = np.inf
            p_lento = min(abs(np.real(polos)))
            ts = 4.0 / p_lento

        if np.isfinite(ts) and ts > 0:
            t_max = max(ts * 2.5, 5.0 / wn)
        else:
            t_max = 10.0 / wn

        t = np.linspace(0, t_max, 1000)

        _, y_step = signal.step(sys, T=t)
        _, y_ramp, _ = signal.lsim(sys, U=t, T=t)

        exp_wn = np.log10(wn)
        w = np.logspace(exp_wn - 2, exp_wn + 2, 1000)
        w_bode, mag, phase = signal.bode(sys, w=w)

        self.txt_resultados.delete("1.0", tk.END)
        resumen = (
            f"--- FUNCIÓN DE TRANSFERENCIA ---\n"
            f"         {1/(L*C):.2e}\n"
            f"G(s) = ----------------------\n"
            f"       s² + {R/L:.1f}s + {1/(L*C):.2e}\n\n"
            f"--- PARÁMETROS DINÁMICOS ---\n"
            f"ωn   = {wn:.2f} rad/s\n"
            f"fn   = {wn/(2*np.pi):.2f} Hz\n"
            f"ζ    = {zeta:.4f}\n"
            f"Tipo : {tipo}\n\n"
            f"--- POLOS Y ESTABILIDAD ---\n"
            f"s1 = {polos[0].real:.1f} {polos[0].imag:+.1f}j\n"
            f"s2 = {polos[1].real:.1f} {polos[1].imag:+.1f}j\n"
            f"Estado: {'Estable (Semiplano Izq.)' if all(p.real < 0 for p in polos) else 'Marginalmente Estable'}\n\n"
            f"--- DESEMPEÑO ESCALÓN ---\n"
            f"Sobrepaso (Mp) : {mp:.2f} %\n"
            f"Tiempo pico    : {tp*1000:.3f} ms\n"
            f"Asentamiento   : {ts*1000:.3f} ms\n"
            f"Error Rampa ess: {R*C*1000:.3f} ms\n"
        )
        self.txt_resultados.insert(tk.END, resumen)

        self.fig.clear()

        ax1 = self.fig.add_subplot(2, 2, 1)
        ax1.axhline(0, color="black", linewidth=0.8)
        ax1.axvline(0, color="black", linewidth=0.8)
        ax1.scatter(
            np.real(polos),
            np.imag(polos),
            marker="x",
            s=90,
            color="#dc2626",
            linewidths=2,
            label="Polos",
        )
        ax1.set_title("1. Plano Complejo s (Polos)", fontsize=10, fontweight="bold")
        ax1.set_xlabel("Eje Real σ (s⁻¹)", fontsize=8.5)
        ax1.set_ylabel("Eje Imaginario jω (rad/s)", fontsize=8.5)
        ax1.grid(True, linestyle="--", alpha=0.5)

        ax2 = self.fig.add_subplot(2, 2, 2)
        ax2.plot(t * 1000, np.ones_like(t), "--", color="#64748b", label="Entrada u(t)")
        ax2.plot(t * 1000, y_step, color="#1d4ed8", linewidth=1.8, label="Salida Vo(t)")
        ax2.set_title("2. Respuesta al Escalón Unitario", fontsize=10, fontweight="bold")
        ax2.set_xlabel("Tiempo (ms)", fontsize=8.5)
        ax2.set_ylabel("Voltaje (V)", fontsize=8.5)
        ax2.legend(fontsize=8)
        ax2.grid(True, linestyle="--", alpha=0.5)

        ax3 = self.fig.add_subplot(2, 2, 3)
        ax3.plot(t * 1000, t * 1000, "--", color="#64748b", label="Entrada Rampa")
        ax3.plot(t * 1000, y_ramp * 1000, color="#0f766e", linewidth=1.8, label="Salida Vo(t)")
        ax3.set_title("3. Respuesta a la Rampa Unitaria", fontsize=10, fontweight="bold")
        ax3.set_xlabel("Tiempo (ms)", fontsize=8.5)
        ax3.set_ylabel("Voltaje (mV)", fontsize=8.5)
        ax3.legend(fontsize=8)
        ax3.grid(True, linestyle="--", alpha=0.5)

        ax4 = self.fig.add_subplot(2, 2, 4)
        ax4.semilogx(w_bode, mag, color="#1e3a8a", linewidth=1.8, label="Magnitud (dB)")
        ax4.set_title("4. Diagrama de Bode", fontsize=10, fontweight="bold")
        ax4.set_xlabel("Frecuencia ω (rad/s)", fontsize=8.5)
        ax4.set_ylabel("Magnitud (dB)", color="#1e3a8a", fontsize=8.5)
        ax4.tick_params(axis="y", labelcolor="#1e3a8a")
        ax4.grid(True, which="both", linestyle="--", alpha=0.5)

        ax4_fase = ax4.twinx()
        ax4_fase.semilogx(
            w_bode, phase, "--", color="#d97706", linewidth=1.5, label="Fase (°)"
        )
        ax4_fase.set_ylabel("Fase (grados)", color="#d97706", fontsize=8.5)
        ax4_fase.tick_params(axis="y", labelcolor="#d97706")
        ax4_fase.set_yticks([0, -45, -90, -135, -180])

        self.fig.tight_layout()
        self.canvas.draw()


if __name__ == "__main__":
    root = tk.Tk()
    app = SimuladorRLCApp(root)
    root.mainloop()
