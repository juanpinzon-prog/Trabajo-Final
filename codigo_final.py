"""
Aplicación Quiz Economía/Finanzas con ML - Interfaz gráfica tkinter + recomendaciones KNN
"""
import tkinter as tk
from tkinter import ttk, messagebox
from pathlib import Path
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

import pandas as pd
import numpy as np

# Módulos personalizados
from core.banco_preguntas import BancoPreguntas      # Gestión de preguntas por categoría/tema
from core.quiz_engine import QuizEngine              # Lógica del quiz (navegación, calificación)
from core.ml_recommender import MLRecommender        # Modelo KNN para recomendaciones
from core.charts import grafico_barras_por_tema, grafico_linea_evolucion, grafico_pie_dificultad  # Gráficos

class ScrollableFrame(ttk.Frame):
    """Frame con scroll vertical automático usando Canvas"""
    
    def __init__(self, master, **kwargs):
        super().__init__(master, **kwargs)

        # Canvas principal con scrollbar
        self.canvas = tk.Canvas(self, highlightthickness=0)
        self.vsb = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.vsb.set)

        self.vsb.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)

        # Frame interno donde se agregan widgets
        self.body = ttk.Frame(self.canvas)
        self._body_window = self.canvas.create_window((0, 0), window=self.body, anchor="nw")

        # Ajustar región de scroll cuando cambia el contenido
        self.body.bind("<Configure>", self._on_body_configure)
        # Ajustar ancho del body al canvas
        self.canvas.bind("<Configure>", self._on_canvas_configure)

        # Soporte rueda del mouse (Windows/Mac)
        self.body.bind("<Enter>", self._bind_mousewheel)
        self.body.bind("<Leave>", self._unbind_mousewheel)
        # Soporte Linux
        self.canvas.bind_all("<Button-4>", self._on_mousewheel_linux_up)
        self.canvas.bind_all("<Button-5>", self._on_mousewheel_linux_down)

    def _on_body_configure(self, event):
        """Actualiza región de scroll cuando cambia tamaño del contenido"""
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _on_canvas_configure(self, event):
        """Ajusta ancho del body al ancho visible del canvas"""
        self.canvas.itemconfigure(self._body_window, width=event.width)

    def _bind_mousewheel(self, _):
        """Activa scroll con rueda del mouse al entrar al área"""
        self.canvas.bind_all("<MouseWheel>", self._on_mousewheel)

    def _unbind_mousewheel(self, _):
        """Desactiva scroll con rueda del mouse al salir del área"""
        self.canvas.unbind_all("<MouseWheel>")

    def _on_mousewheel(self, event):
        """Maneja eventos de rueda del mouse (Windows/Mac)"""
        delta = int(-1*(event.delta/120))
        self.canvas.yview_scroll(delta, "units")

    def _on_mousewheel_linux_up(self, event):
        """Scroll hacia arriba en Linux"""
        self.canvas.yview_scroll(-3, "units")

    def _on_mousewheel_linux_down(self, event):
        """Scroll hacia abajo en Linux"""
        self.canvas.yview_scroll(3, "units")


class App:
    """Clase principal de la aplicación - Maneja todas las vistas y lógica del quiz"""
    
    def __init__(self, master):
        """Inicializa la aplicación y sus componentes"""
        self.master = master
        master.title("Quiz Econ/Finanzas con ML")
        master.geometry("900x650")

        self._build_styles()   # Configura estilos visuales
        self._build_frames()   # Crea frame principal

        # Variables de configuración del quiz
        self.sel_micro = tk.BooleanVar(value=True)          # Selección categoría Micro
        self.sel_macro = tk.BooleanVar(value=True)          # Selección categoría Macro
        self.sel_fin = tk.BooleanVar(value=True)            # Selección categoría Finanzas
        self.modo_adaptativo = tk.BooleanVar(value=False)   # Modo ML activado
        self.n_preguntas = tk.IntVar(value=8)               # Número de preguntas fijo
        self.dificultad_fija = tk.StringVar(value="")       # Dificultad opcional (1,2,3)
        self.temas_vars = {}                                # Dict con temas seleccionados

        self._load_data()                      # Carga banco de preguntas desde CSVs
        self._view_inicio()                    # Muestra pantalla inicial
        self._quiz_timer_id = None             # ID del timer global (10 min)
        self._quiz_seg_restantes = 0           # Segundos restantes

        self.reco = MLRecommender()            # Modelo KNN para recomendaciones
        self._ml_fit_info = None               # Métricas del entrenamiento


    def _build_styles(self):
        """Configura estilos visuales de ttk"""
        style = ttk.Style()
        try:
            style.theme_use('vista')  # Tema Windows (si está disponible)
        except:
            pass
        # Configuración de fuentes y padding
        style.configure('Title.TLabel', font=('Helvetica', 18, 'bold'))
        style.configure('TLabel', font=('Helvetica', 12))
        style.configure('TButton', font=('Helvetica', 12), padding=8)
        style.configure('TLabelframe', padding=8)
        style.configure('TLabelframe.Label', font=('Helvetica', 12, 'bold'))


    def _build_frames(self):
        """Crea frame principal de la aplicación"""
        self.main = ttk.Frame(self.master, padding=10)
        self.main.pack(fill='both', expand=True)

    def _load_data(self):
        """Carga banco de preguntas desde archivos CSV"""
        paths = [
            'data/preguntas_micro.csv',      # Microeconomía
            'data/preguntas_macro.csv',      # Macroeconomía
            'data/preguntas_finanzas.csv'   # Finanzas
        ]
        self.banco = BancoPreguntas(paths)

    # =============== VISTAS / PANTALLAS ===============
    
    def _clear(self):
        """Limpia todos los widgets del frame principal"""
        for w in self.main.winfo_children():
            w.destroy()

    def _view_inicio(self):
        """Pantalla inicial con título y botón para configurar"""
        self._clear()
        ttk.Label(self.main, text="Quiz de Micro / Macro / Finanzas", style='Title.TLabel').pack(pady=10)
        ttk.Button(self.main, text="Configurar Quiz", command=self._view_config).pack(pady=10)

    def _view_config(self):
        """Pantalla de configuración: categorías, temas, número de preguntas, etc."""
        self._clear()

        frm = ttk.Frame(self.main)
        frm.pack(fill='both', expand=True)

        # Panel de categorías (Micro, Macro, Finanzas)
        catf = ttk.Labelframe(frm, text="Categorías")
        catf.pack(side='left', fill='y', padx=10, pady=10)
        ttk.Checkbutton(catf, text="Micro", variable=self.sel_micro, command=self._refresh_temas).pack(anchor='w')
        ttk.Checkbutton(catf, text="Macro", variable=self.sel_macro, command=self._refresh_temas).pack(anchor='w')
        ttk.Checkbutton(catf, text="Finanzas", variable=self.sel_fin, command=self._refresh_temas).pack(anchor='w')

        # Panel de temas (se actualiza dinámicamente según categorías)
        self.temaf = ttk.Labelframe(frm, text="Temas")
        self.temaf.pack(side='left', fill='both', expand=True, padx=10, pady=10)

        # Panel de opciones del quiz
        optf = ttk.Labelframe(frm, text="Opciones")
        optf.pack(side='left', fill='y', padx=10, pady=10)

        # Siempre 8 preguntas fijas (sin opción de cambio)
        ttk.Label(optf, text="Preguntas: 8 (fijas)", font=('Arial', 10, 'bold')).pack(anchor='w', pady=4)

        ttk.Checkbutton(optf, text="Modo adaptativo (ML)", variable=self.modo_adaptativo).pack(anchor='w', pady=6)

        ttk.Label(optf, text="Dificultad fija (opcional):").pack(anchor='w', pady=(8,0))
        dd = ttk.Combobox(optf, values=["", "1", "2", "3"], textvariable=self.dificultad_fija, state="readonly")
        dd.pack(anchor='w')

        # Botones de navegación
        bf = ttk.Frame(self.main)
        bf.pack(fill='x', pady=10)
        ttk.Button(bf, text="Volver", command=self._view_inicio).pack(side='left')
        ttk.Button(bf, text="Comenzar", command=self._comenzar_quiz).pack(side='right')

        self._refresh_temas()  # Carga temas disponibles

    def _refresh_temas(self):
        """Actualiza lista de temas disponibles según categorías seleccionadas"""
        for w in self.temaf.winfo_children():
            w.destroy()
        categorias = []
        if self.sel_micro.get(): categorias.append('micro')
        if self.sel_macro.get(): categorias.append('macro')
        if self.sel_fin.get():   categorias.append('finanzas')

        temas = self.banco.temas_disponibles(categorias)
        self.temas_vars = {}
        for t in temas:
            v = tk.BooleanVar(value=True)
            self.temas_vars[t] = v
            ttk.Checkbutton(self.temaf, text=t, variable=v).pack(anchor='w')

    def _comenzar_quiz(self):
        """Valida configuración e inicia el quiz"""
        # Siempre 8 preguntas fijas
        N_FIJAS = 8

        # Recopila categorías seleccionadas
        categorias = []
        if self.sel_micro.get(): categorias.append('micro')
        if self.sel_macro.get(): categorias.append('macro')
        if self.sel_fin.get():   categorias.append('finanzas')

        if not categorias:
            messagebox.showwarning("Atención", "Elige al menos una categoría.")
            return

        # Valida temas seleccionados
        temas_sel = [t for t, v in self.temas_vars.items() if v.get()]
        if not temas_sel:
            messagebox.showwarning("Atención", "Elige al menos un tema.")
            return

        # Filtra preguntas según configuración
        dif = self.dificultad_fija.get()
        df = self.banco.filtrar(categorias, temas_sel, dificultad=int(dif) if dif else None)
        disp = len(df)

        if disp == 0:
            messagebox.showinfo("Sin preguntas", "No hay preguntas para ese filtro.")
            return

        # Ajusta cantidad si no hay suficientes preguntas
        nreq = min(N_FIJAS, disp)
        if disp < N_FIJAS:
            messagebox.showinfo("Ajuste de cantidad", f"Solo hay {disp} preguntas disponibles. Se usarán {disp}.")

        # Samplea preguntas aleatorias
        df = self.banco.samplear(df, n=nreq)
        if df.empty:
            messagebox.showinfo("Sin preguntas", "No hay preguntas para ese filtro.")
            return

        # Inicializa motor del quiz
        self.quiz = QuizEngine(df)

        # Carga modelo ML si existe
        self.reco.load()

        # Muestra vista del quiz
        self._view_quiz()

        # Inicia timer global (10 minutos = 600 segundos)
        self._iniciar_timer_quiz(total_seg=600)


    def _view_quiz(self):
        """Pantalla principal del quiz con pregunta actual y opciones"""
        self._clear()

        # Top bar: info y timer
        top = ttk.Frame(self.main)
        top.pack(fill='x')
        self.lbl_info = ttk.Label(top, text="Pregunta 1/1")
        self.lbl_info.pack(side='left', padx=6, pady=6)

        self.lbl_dif = ttk.Label(top, text="Dificultad: -")
        self.lbl_dif.pack(side='left', padx=12)

        self.lbl_quiz_timer = ttk.Label(top, text="Tiempo restante: 10:00")
        self.lbl_quiz_timer.pack(side='right', padx=6)

        # Enunciado
        self.lbl_p = ttk.Label(self.main, text="", wraplength=800, font=('Helvetica', 13, 'bold'))
        self.lbl_p.pack(pady=12)

        # Botones de opciones
        self.btns = []
        self.frm_btns = ttk.Frame(self.main)
        self.frm_btns.pack(pady=10)
        for letra in ['a','b','c','d']:
            b = ttk.Button(self.frm_btns, text="", command=lambda L=letra: self._marcar_opcion(L), width=60)
            b.pack(pady=4)
            self.btns.append(b)

        # Feedback de selección (sin revelar correcta)
        self.lbl_res = ttk.Label(self.main, text="", foreground='blue')
        self.lbl_res.pack(pady=6)

        # Navegación
        nav = ttk.Frame(self.main)
        nav.pack(fill='x', pady=10)
        ttk.Button(nav, text="Anterior", command=self._ir_anterior).pack(side='left')
        ttk.Button(nav, text="Siguiente", command=self._ir_siguiente).pack(side='left', padx=6)
        ttk.Button(nav, text="Finalizar", command=self._finalizar_quiz).pack(side='right')

        # Carga inicial de la primera pregunta
        self._cargar_pregunta()

    def _cargar_pregunta(self):
        """Carga y muestra la pregunta actual con sus opciones"""
        q = self.quiz.pregunta_actual()
        if q is None:
            # No hay pregunta (edge case): finalizar
            self._finalizar_quiz()
            return

        # Inicia medición de tiempo de esta pregunta
        self.quiz.iniciar_pregunta()

        # Actualiza información de la pregunta
        self.lbl_info.config(text=f"Pregunta {self.quiz.idx+1}/{self.quiz.total}")
        self.lbl_dif.config(text=f"Dificultad: {q['dificultad']}")
        self.lbl_p.config(text=q['pregunta'])

        # Muestra las 4 opciones
        self.btns[0].config(text=f"A) {q['opcion_a']}")
        self.btns[1].config(text=f"B) {q['opcion_b']}")
        self.btns[2].config(text=f"C) {q['opcion_c']}")
        self.btns[3].config(text=f"D) {q['opcion_d']}")

        # Habilita botones (permite cambiar respuesta hasta finalizar)
        for b in self.btns:
            try:
                b.state(['!disabled'])
            except Exception:
                b['state'] = 'normal'

        # Si ya había una selección previa, la muestra
        elegida = self.quiz.elegidas[self.quiz.idx]
        if elegida:
            self.lbl_res.config(text=f"Seleccionado: {elegida.upper()}", foreground='blue')
        else:
            self.lbl_res.config(text="")

    def _responder(self, letra):
        """Procesa respuesta (función heredada, no usada actualmente)"""
        ok, corr = self.quiz.responder(letra)
        if ok:
            self.lbl_res.config(text="¡Correcto! ✅", foreground='green')
        else:
            self.lbl_res.config(text=f"Incorrecto ❌   Respuesta correcta: {str(corr).upper()}", foreground='red')

        # siguiente (con un pequeño delay)
        self.master.after(1000, self._siguiente_logica)

    def _siguiente_logica(self):
        """Lógica para avanzar a siguiente pregunta (con soporte ML adaptativo)"""
        # Si modo adaptativo, podríamos reordenar la siguiente pregunta en función de recomendación
        if self.quiz.modo_adaptativo and self.reco.clf is not None:
            # Aquí simplificamos: solo mostramos la siguiente (el set ya está sampleado).
            # En una versión avanzada, podrías insertar una nueva pregunta recomendada.
            pass
        self._cargar_pregunta()

    def _view_resultados(self):
        self._clear()

        # Calificar y obtener detalle
        puntaje, total, df_detalle = self.quiz.finalizar()
        self._df_detalle = df_detalle  
        # Guardar histórico ANTES de entrenar
        try:
            self.quiz.guardar_en_historico('data/historico_respuestas.csv')
        except Exception:
            pass
        # (Re)entrenar KNN con todo el histórico
        self._ml_fit_info = self.reco.fit_from_csv('data/historico_respuestas.csv')

        # DF para gráficos 
        df = pd.DataFrame({
            'id': df_detalle['id'],
            'categoria': df_detalle['categoria'],
            'tema': df_detalle['tema'],
            'dificultad': df_detalle['dificultad'],
            'correcta': df_detalle['correcta_bool'],
            'opcion_elegida': df_detalle['opcion_elegida'],
            'opcion_correcta': df_detalle['correcta'],
            'tiempo_seg': df_detalle['tiempo_seg'],
        })
        self._gabarito_df = df_detalle.copy()

        rootf = ttk.Frame(self.main)
        rootf.pack(fill='both', expand=True)

        scroll = ScrollableFrame(rootf)
        scroll.pack(side='top', fill='both', expand=True)

        # Footer fijo (abajo)
        footer = ttk.Frame(rootf)
        footer.pack(side='bottom', fill='x')

        body = scroll.body

        # Header / resumen
        pct = 100.0 * puntaje / total if total else 0
        ttk.Label(body, text="Resultados", style='Title.TLabel').pack(pady=10, anchor='w')
        ttk.Label(body, text=f"Puntaje: {puntaje}/{total}  ({pct:.1f}%)").pack(pady=5, anchor='w')

        # BLOQUE ML
        ml_frame = ttk.Labelframe(body, text="Modelo (KNN) - Entrenamiento y Recomendaciones")
        ml_frame.pack(fill='x', padx=8, pady=6)

        info = self._ml_fit_info or {}
        n_muestras = info.get('n_samples')
        acc = info.get('test_acc')
        txt_acc = f"{acc*100:.1f}%" if isinstance(acc, float) else "N/A"
        ttk.Label(ml_frame, text=f"Modelo entrenado: {'Sí' if info.get('trained') else 'No'} | "
                                f"Muestras usadas: {n_muestras if n_muestras is not None else 'N/A'} | "
                                f"Accuracy (hold-out): {txt_acc}").pack(anchor='w', padx=8, pady=4)

        try:
            if self.reco.is_ready():
                categorias_usadas = sorted(df['categoria'].dropna().unique().tolist())
                temas_usados = sorted(df['tema'].dropna().unique().tolist())
                sugerencias = self.reco.recomendar(categorias_usadas, temas_usados,
                                                dificultades=(1,2,3), tiempo_seg=10,
                                                objetivo=(0.6,0.75), top_k=5)
                if sugerencias:
                    s0 = sugerencias[0]
                    ttk.Label(ml_frame, text=f"Sugerencia principal → "
                                            f"{s0['categoria']} / {s0['tema']} / Dificultad {s0['dificultad']} "
                                            f"(p≈{s0['proba']:.2f})",
                            foreground='blue').pack(anchor='w', padx=8, pady=(0,6))

                    # mini tabla top-5 recomendaciones
                    cols_rec = ("Cat","Tema","Dif","p")
                    table_rec = ttk.Treeview(ml_frame, columns=cols_rec, show="headings", height=5)
                    for c,w in [("Cat",120),("Tema",200),("Dif",60),("p",80)]:
                        table_rec.heading(c, text=c)
                        table_rec.column(c, width=w, anchor="center" if c in ("Dif","p") else "w")
                    for r in sugerencias:
                        table_rec.insert("", "end", values=(r['categoria'], r['tema'], r['dificultad'], f"{r['proba']:.2f}"))
                    # Scroll propio de la tabla de recomendaciones (por si excede)
                    rec_vsb = ttk.Scrollbar(ml_frame, orient="vertical", command=table_rec.yview)
                    table_rec.configure(yscrollcommand=rec_vsb.set)
                    table_rec.pack(side="left", fill='x', expand=True, padx=(8,0), pady=(0,6))
                    rec_vsb.pack(side="left", fill="y", pady=(0,6))
                else:
                    ttk.Label(ml_frame, text="(Aún no hay suficientes datos para recomendar en el rango objetivo.)")\
                        .pack(anchor='w', padx=8, pady=4)
            else:
                ttk.Label(ml_frame, text="(El modelo se creará automáticamente cuando haya más datos en el histórico.)")\
                    .pack(anchor='w', padx=8, pady=4)
        except Exception:
            ttk.Label(ml_frame, text="(No se pudo generar recomendación por un error inesperado)")\
                .pack(anchor='w', padx=8, pady=4)

        # GRÁFICAS
        charts_frame = ttk.Frame(body)
        charts_frame.pack(fill='both', expand=True, padx=6, pady=6)

        figs = [
            grafico_barras_por_tema(df),
            grafico_linea_evolucion(df),
            grafico_pie_dificultad(df)
        ]
        for fig in figs:
            canvas = FigureCanvasTkAgg(fig, master=charts_frame)
            canvas.draw()
            widget = canvas.get_tk_widget()
            widget.pack(side='left', fill='both', expand=True, padx=6, pady=6)

        # GABARITO
        control_frame = ttk.Frame(body)
        control_frame.pack(fill='x', padx=6, pady=(4,0))
        self._solo_incorrectas = tk.BooleanVar(value=False)
        ttk.Checkbutton(control_frame, text="Mostrar solo incorrectas",
                        variable=self._solo_incorrectas,
                        command=self._refrescar_gabarito).pack(anchor='w')

        table_frame = ttk.Frame(body)
        table_frame.pack(fill='both', expand=True, padx=6, pady=6)

        cols = ("#", "Categoría", "Tema", "Dif", "Pregunta", "Elegida", "Correcta", "Estado")
        self.tree = ttk.Treeview(table_frame, columns=cols, show="headings", height=10)
        for c, w in [
            ("#", 50), ("Categoría", 100), ("Tema", 140), ("Dif", 50),
            ("Pregunta", 520), ("Elegida", 80), ("Correcta", 80), ("Estado", 80)
        ]:
            self.tree.heading(c, text=c)
            self.tree.column(c, width=w, anchor="center" if c in ("#", "Dif", "Elegida", "Correcta", "Estado") else "w")

        vsb = ttk.Scrollbar(table_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=vsb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        vsb.pack(side="right", fill="y")

        self.tree.tag_configure("ok", foreground="green")
        self.tree.tag_configure("fail", foreground="red")

        # Cargar filas
        self._refrescar_gabarito()
        self.tree.bind("<Double-1>", self._ver_pregunta_detalle)

        # FOOTER FIJO (SIEMPRE VISIBLE)
        ttk.Separator(footer, orient="horizontal").pack(fill='x', pady=(6,6))
        ttk.Button(footer, text="Volver al inicio", command=self._view_inicio).pack(side='left', padx=6, pady=6)
        ttk.Button(footer, text="Salir", command=self.master.quit).pack(side='right', padx=6, pady=6)

    def _refrescar_gabarito(self):
        """Actualiza tabla de respuestas (gabarito) con opción de filtrar incorrectas"""
        # Limpia tabla actual
        for it in self.tree.get_children():
            self.tree.delete(it)

        df_detalle = self._gabarito_df
        mostrar_solo_incorrectas = self._solo_incorrectas.get()

        # Recorre cada pregunta y agrega fila a la tabla
        for i, row in df_detalle.iterrows():
            elegida = (row.get("opcion_elegida", "") or "").strip().upper()
            correcta = str(row.get("correcta", "")).strip().upper()
            ok = (elegida != "" and elegida == correcta)
            # Salta correctas si solo se muestran incorrectas
            if mostrar_solo_incorrectas and ok:
                continue

            # Trunca pregunta si es muy larga
            preg = str(row.get("pregunta", ""))
            if len(preg) > 90:
                preg = preg[:90] + "…"

            estado = "✔" if ok else "✘"
            # Inserta fila en tabla con colores
            self.tree.insert(
                "", "end", iid=str(i),
                values=(i+1, row.get("categoria",""), row.get("tema",""), row.get("dificultad",""),
                        preg, elegida, correcta, estado),
                tags=("ok" if ok else "fail",)
            )


    def _iniciar_timer_quiz(self, total_seg=600):
        """Inicia el timer global del quiz (por defecto 10 minutos)"""
        # Cancela timer previo si existe
        if self._quiz_timer_id is not None:
            try:
                self.master.after_cancel(self._quiz_timer_id)
            except Exception:
                pass
            self._quiz_timer_id = None
        self._quiz_seg_restantes = int(total_seg)
        self._tick_timer_quiz()

    def _tick_timer_quiz(self):
        """Actualiza el timer cada segundo (cuenta regresiva)"""
        # Formatea tiempo como mm:ss
        m = self._quiz_seg_restantes // 60
        s = self._quiz_seg_restantes % 60
        if hasattr(self, 'lbl_quiz_timer'):
            self.lbl_quiz_timer.config(text=f"Tiempo restante: {m:02d}:{s:02d}")
        # Verifica si se acabó el tiempo
        if self._quiz_seg_restantes <= 0:
            messagebox.showinfo("Tiempo agotado", "Se acabó el tiempo del quiz.")
            self._finalizar_quiz()
            return
        self._quiz_seg_restantes -= 1
        self._quiz_timer_id = self.master.after(1000, self._tick_timer_quiz)

    def _detener_timer_quiz(self):
        """Detiene el timer global del quiz"""
        if self._quiz_timer_id is not None:
            try:
                self.master.after_cancel(self._quiz_timer_id)
            except Exception:
                pass
            self._quiz_timer_id = None

    def _marcar_opcion(self, letra):
        """Marca la opción elegida sin calificar (califica al finalizar)"""
        self.quiz.marcar_respuesta(letra)
        self.lbl_res.config(text=f"Seleccionado: {letra.upper()}", foreground='blue')

    def _ir_siguiente(self):
        """Avanza a la siguiente pregunta"""
        self.quiz.ir_siguiente()
        self._cargar_pregunta()

    def _ir_anterior(self):
        """Retrocede a la pregunta anterior"""
        self.quiz.ir_anterior()
        self._cargar_pregunta()

    def _finalizar_quiz(self):
        """Finaliza el quiz, detiene timer y muestra resultados"""
        # Detiene el timer global
        self._detener_timer_quiz()
        # Califica y muestra resultados
        self._view_resultados()

    def _ver_pregunta_detalle(self, event):
        """Muestra ventana emergente con detalle completo de la pregunta"""
        item = self.tree.selection()
        if not item:
            return
        idx = int(item[0])
        row = self._df_detalle.iloc[idx]
        
        # Ventana emergente
        top = tk.Toplevel(self.master)
        top.title(f"Detalle - Pregunta {idx+1}")
        top.geometry("600x500")
        
        frame = ttk.Frame(top, padding=15)
        frame.pack(fill='both', expand=True)
        
        # Información
        ttk.Label(frame, text=f"Categoría: {row['categoria']}", font=('Helvetica', 11)).pack(anchor='w', pady=2)
        ttk.Label(frame, text=f"Tema: {row['tema']}", font=('Helvetica', 11)).pack(anchor='w', pady=2)
        ttk.Label(frame, text=f"Dificultad: {row['dificultad']}", font=('Helvetica', 11)).pack(anchor='w', pady=2)
        ttk.Label(frame, text="", font=('Helvetica', 1)).pack(pady=5)
        
        # Pregunta
        ttk.Label(frame, text="Pregunta:", font=('Helvetica', 11, 'bold')).pack(anchor='w', pady=2)
        preg_txt = tk.Text(frame, height=4, wrap='word', font=('Helvetica', 10))
        preg_txt.insert('1.0', row['pregunta'])
        preg_txt.config(state='disabled')
        preg_txt.pack(fill='x', pady=5)
        
        # Opciones
        ttk.Label(frame, text="Opciones:", font=('Helvetica', 11, 'bold')).pack(anchor='w', pady=5)
        for letra in ['a', 'b', 'c', 'd']:
            opc = row.get(f'opcion_{letra}', '')
            ttk.Label(frame, text=f"{letra.upper()}) {opc}", font=('Helvetica', 10)).pack(anchor='w', pady=2)
        
        ttk.Label(frame, text="", font=('Helvetica', 1)).pack(pady=5)
        
        # Respuestas
        elegida = (row.get('opcion_elegida', '') or '').strip().upper()
        correcta = str(row.get('correcta', '')).strip().upper()
        
        ttk.Label(frame, text=f"Tu respuesta: {elegida if elegida else '(Sin responder)'}", 
                 font=('Helvetica', 11), foreground='blue').pack(anchor='w', pady=2)
        ttk.Label(frame, text=f"Respuesta correcta: {correcta}", 
                 font=('Helvetica', 11), foreground='green').pack(anchor='w', pady=2)
        
        estado = "✅ Correcto" if (elegida and elegida == correcta) else "❌ Incorrecto"
        color = 'green' if (elegida and elegida == correcta) else 'red'
        ttk.Label(frame, text=estado, font=('Helvetica', 12, 'bold'), foreground=color).pack(anchor='w', pady=10)
        
        # Botón cerrar
        ttk.Button(frame, text="Cerrar", command=top.destroy).pack(pady=10)


def main():
    """Función principal - Inicia la aplicación"""
    root = tk.Tk()
    app = App(root)
    root.mainloop()

if __name__ == "__main__":
    main()
