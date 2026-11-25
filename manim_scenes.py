"""Didactic Manim scenes for the Sepsis investigation HTML report."""
from __future__ import annotations

from manim import (
    BLUE,
    BOLD,
    DOWN,
    GOLD,
    GRAY,
    GREEN,
    LEFT,
    LIGHT_GRAY,
    ORANGE,
    ORIGIN,
    PURPLE,
    RED,
    RIGHT,
    TEAL,
    UP,
    WHITE,
    YELLOW,
    Arrow,
    Axes,
    Circle,
    Create,
    DashedLine,
    Dot,
    FadeIn,
    FadeOut,
    GrowArrow,
    Indicate,
    Line,
    MarkupText,
    Rectangle,
    RoundedRectangle,
    Scene,
    Square,
    Text,
    Transform,
    VGroup,
    ValueTracker,
    Write,
    always_redraw,
    config,
)
import numpy as np

config.background_color = "#0b1623"


class UtilityScorePhysioNet(Scene):
    """Animates the official PhysioNet 2019 piecewise clinical utility function."""

    def construct(self) -> None:
        title = Text("PhysioNet 2019: Utility Score Clínica", font_size=32, weight=BOLD, color=WHITE).to_edge(UP, buff=0.35)
        subtitle = MarkupText(
            "Recompensa detecção precoce (−6h) • Penaliza alarme falso (−0,05/h) e atraso (−2,0)",
            font_size=19,
            color=LIGHT_GRAY,
        ).next_to(title, DOWN, buff=0.14)

        axes = Axes(
            x_range=[-18, 6, 3],
            y_range=[-2.2, 1.3, 0.5],
            x_length=11.8,
            y_length=4.7,
            axis_config={"color": GRAY, "include_numbers": True, "font_size": 18},
            tips=False,
        ).shift(DOWN * 0.55)

        x_lbl = MarkupText("Horas relativas a <i>t</i><sub>sepsis</sub> (h)", font_size=18, color=LIGHT_GRAY).next_to(axes.x_axis, DOWN, buff=0.35)
        y_lbl = MarkupText("Utilidade <i>U</i>(<i>t</i>)", font_size=17, color=LIGHT_GRAY).next_to(axes.y_axis.get_top(), LEFT, buff=0.18).shift(DOWN * 0.25)

        # Piecewise U_TP curve
        tp_early = axes.plot(lambda t: -0.05, x_range=[-18, -12], color=ORANGE, stroke_width=5)
        tp_rise = axes.plot(lambda t: (t + 12.0) / 6.0, x_range=[-12, -6], color=GREEN, stroke_width=6)
        tp_fall = axes.plot(lambda t: (3.0 - t) / 9.0, x_range=[-6, 3], color=TEAL, stroke_width=6)
        tp_after = axes.plot(lambda t: 0.0, x_range=[3, 6], color=GRAY, stroke_width=4)

        # Piecewise U_FN curve (dashed red)
        fn_mid = axes.plot(lambda t: -2.0 * (t + 6.0) / 9.0, x_range=[-6, 3], color=RED, stroke_width=5)

        onset_line = DashedLine(
            axes.c2p(0, -2.2), axes.c2p(0, 1.25), color=WHITE, dash_length=0.12, stroke_width=3
        )
        onset_txt = MarkupText("<i>t</i><sub>sepsis</sub> = 0h", font_size=18, color=WHITE).next_to(onset_line, UP, buff=0.08)

        opt_line = DashedLine(
            axes.c2p(-6, 0), axes.c2p(-6, 1.0), color=YELLOW, dash_length=0.10, stroke_width=3
        )
        opt_dot = Dot(axes.c2p(-6, 1.0), color=YELLOW, radius=0.09)
        opt_txt = MarkupText("Pico +1,0 em −6h", font_size=19, color=YELLOW).next_to(opt_dot, UP, buff=0.12)

        fn_txt = MarkupText("<i>U</i><sub>FN</sub> (sem alarme): −2,0 em +3h", font_size=17, color=RED).move_to(axes.c2p(-9.8, -1.55))
        fn_arrow = Arrow(fn_txt.get_right(), axes.c2p(2.7, -1.96), buff=0.12, color=RED, stroke_width=3)
        fp_txt = MarkupText("<i>U</i><sub>FP</sub> = −0,05/h (fadiga)", font_size=18, color=ORANGE).move_to(axes.c2p(-13.8, 0.42))

        self.play(Write(title), FadeIn(subtitle), run_time=1.0)
        self.play(Create(axes), FadeIn(x_lbl), FadeIn(y_lbl), run_time=1.1)
        self.play(Create(onset_line), FadeIn(onset_txt), run_time=0.7)
        self.wait(0.8)

        self.play(Create(tp_early), FadeIn(fp_txt), run_time=0.8)
        self.play(Create(tp_rise), Create(tp_fall), Create(tp_after), run_time=1.4)
        self.play(Create(opt_line), FadeIn(opt_dot), FadeIn(opt_txt), run_time=0.9)
        self.wait(0.9)

        self.play(Create(fn_mid), FadeIn(fn_txt), GrowArrow(fn_arrow), run_time=1.1)
        self.wait(0.8)

        # Animated alert tracker sweeping across the optimal window
        t_tracker = ValueTracker(-15.0)
        moving_dot = always_redraw(
            lambda: Dot(
                axes.c2p(
                    t_tracker.get_value(),
                    -0.05
                    if t_tracker.get_value() < -12
                    else (
                        (t_tracker.get_value() + 12.0) / 6.0
                        if t_tracker.get_value() <= -6
                        else ((3.0 - t_tracker.get_value()) / 9.0 if t_tracker.get_value() <= 3 else 0.0)
                    ),
                ),
                color=GOLD,
                radius=0.11,
            )
        )
        self.add(moving_dot)
        self.play(t_tracker.animate.set_value(-6.0), run_time=1.6)
        self.play(Indicate(opt_dot, color=YELLOW), run_time=0.7)
        self.play(t_tracker.animate.set_value(2.5), run_time=1.4)

        norm_box = RoundedRectangle(width=6.6, height=0.68, corner_radius=0.12, color=BLUE, fill_color="#122842", fill_opacity=0.9)
        norm_box.to_edge(DOWN, buff=0.18)
        norm_txt = MarkupText(
            "<i>U</i><sub>norm</sub> = (<i>U</i><sub>modelo</sub> − <i>U</i><sub>nula</sub>) / (<i>U</i><sub>oráculo</sub> − <i>U</i><sub>nula</sub>) ∈ [0, 1]",
            font_size=19,
            color=WHITE,
        ).move_to(norm_box)
        self.play(FadeIn(norm_box), Write(norm_txt), run_time=1.0)
        self.wait(2.8)


class AurocVsAuprcImbalance(Scene):
    """Illustrates why AUPRC is stricter than AUROC under ~1.8% hourly sepsis imbalance."""

    def construct(self) -> None:
        title = Text("Desbalanceamento (1,8%): AUROC vs. AUPRC", font_size=31, weight=BOLD, color=WHITE).to_edge(UP, buff=0.35)
        subtitle = MarkupText(
            "100 horas de UTI: 98 horas negativas (cinza) vs. 2 horas sépticas (vermelho)",
            font_size=19,
            color=LIGHT_GRAY,
        ).next_to(title, DOWN, buff=0.14)

        self.play(Write(title), FadeIn(subtitle), run_time=1.0)

        # 10x10 grid of ICU hours
        cells = VGroup()
        for r in range(10):
            for c in range(10):
                is_pos = (r == 0 and c < 2)
                sq = Square(
                    side_length=0.36,
                    color=RED if is_pos else "#3e556e",
                    fill_color=RED if is_pos else "#21354a",
                    fill_opacity=0.9 if is_pos else 0.75,
                    stroke_width=2,
                )
                sq.move_to([-4.6 + c * 0.42, 1.35 - r * 0.42, 0])
                cells.add(sq)

        grid_lbl = MarkupText("Grade de 100 horas (Sepse = 2%)", font_size=18, color=LIGHT_GRAY).next_to(cells, DOWN, buff=0.22)
        self.play(FadeIn(cells), FadeIn(grid_lbl), run_time=1.1)
        self.wait(0.8)

        # Highlight alarm box covering 2 TP + 18 FP (Specificity ~82%, Precision 10%)
        alarm_box = RoundedRectangle(width=4.35, height=0.95, corner_radius=0.1, color=YELLOW, stroke_width=5)
        alarm_box.move_to([-4.6 + 4.5 * 0.42, 1.35 - 0.5 * 0.42, 0])
        alarm_lbl = MarkupText("Alerta do modelo: 2 VP + 18 FP", font_size=19, color=YELLOW).next_to(alarm_box, UP, buff=0.14)

        panel = RoundedRectangle(width=5.7, height=4.4, corner_radius=0.16, color=BLUE, fill_color="#112236", fill_opacity=0.92)
        panel.shift(RIGHT * 3.1 + DOWN * 0.35)

        t1 = MarkupText("<b>AUROC</b> (TPR vs. FPR):", font_size=21, color=TEAL).move_to(panel.get_top() + DOWN * 0.65)
        f1 = MarkupText("FPR = 18 / 98 = <b>18,4%</b>  (Especificidade = 81,6%)", font_size=18, color=WHITE).next_to(t1, DOWN, buff=0.22)
        n1 = MarkupText("→ Grande volume de VN dilui os falsos alarmes", font_size=17, color=LIGHT_GRAY).next_to(f1, DOWN, buff=0.15)

        t2 = MarkupText("<b>AUPRC</b> (Precision vs. Recall):", font_size=21, color=ORANGE).next_to(n1, DOWN, buff=0.55)
        f2 = MarkupText("Precision = 2 / (2 + 18) = <b>10,0%</b>", font_size=19, color=GOLD).next_to(t2, DOWN, buff=0.22)
        n2 = MarkupText("→ Mede diretamente a fadiga de alarme na UTI!", font_size=17, color=LIGHT_GRAY).next_to(f2, DOWN, buff=0.15)

        self.play(Create(alarm_box), FadeIn(alarm_lbl), run_time=1.0)
        self.wait(0.8)
        self.play(FadeIn(panel), Write(t1), FadeIn(f1), FadeIn(n1), run_time=1.3)
        self.wait(1.1)
        self.play(Write(t2), FadeIn(f2), FadeIn(n2), run_time=1.3)
        self.play(Indicate(f2, color=GOLD), run_time=0.8)
        self.wait(2.8)


class GradientBoostingTrees(Scene):
    """Contrasts parallel Random Forest bagging with sequential residual Gradient Boosting."""

    def construct(self) -> None:
        title = Text("Random Forest vs. Gradient Boosting (CatBoost / XGBoost)", font_size=28, weight=BOLD, color=WHITE).to_edge(UP, buff=0.35)
        subtitle = MarkupText(
            "Árvores independentes em paralelo vs. correção sequencial de erros + dados ausentes",
            font_size=18,
            color=LIGHT_GRAY,
        ).next_to(title, DOWN, buff=0.14)
        self.play(Write(title), FadeIn(subtitle), run_time=1.0)

        # Top row: Random Forest (parallel stacked vertically on left so no arrow crosses any box)
        rf_tag = MarkupText("<b>Random Forest (Bagging):</b> árvores independentes em paralelo", font_size=19, color=TEAL).move_to([-0.8, 2.22, 0])
        rf_boxes = VGroup()
        rf_ys = [1.65, 0.95, 0.25]
        for i, ry in enumerate(rf_ys):
            b = RoundedRectangle(width=2.1, height=0.56, corner_radius=0.08, color=TEAL, fill_color="#12313b", fill_opacity=0.9)
            b.move_to([-3.2, ry, 0])
            tx = Text(f"Árvore {i+1}", font_size=17, color=WHITE).move_to(b)
            rf_boxes.add(VGroup(b, tx))
        rf_avg = RoundedRectangle(width=2.6, height=0.82, corner_radius=0.1, color=GREEN, fill_color="#143b28", fill_opacity=0.9).move_to([2.4, 0.95, 0])
        rf_avg_tx = Text("Média de votos", font_size=18, color=WHITE).move_to(rf_avg)
        rf_arrows = VGroup(*[Arrow(rf_boxes[i].get_right(), rf_avg.get_left(), buff=0.14, color=TEAL, stroke_width=4) for i in range(3)])

        self.play(FadeIn(rf_tag), FadeIn(rf_boxes), run_time=1.0)
        self.play(GrowArrow(rf_arrows[0]), GrowArrow(rf_arrows[1]), GrowArrow(rf_arrows[2]), FadeIn(rf_avg), FadeIn(rf_avg_tx), run_time=1.0)
        self.wait(1.0)

        # Bottom row: Gradient Boosting (sequential residuals)
        gb_tag = MarkupText("<b>Gradient Boosting:</b> cada árvore corrige o resíduo <i>r</i><sub><i>m</i></sub> da anterior", font_size=19, color=GOLD).move_to([-0.5, -0.45, 0])
        gb_nodes = VGroup()
        gb_arrows = VGroup()
        markup_labels = [
            "Árvore 1\nŷ<sub>1</sub> = <i>f</i><sub>1</sub>(<i>x</i>)",
            "Árvore 2\najusta <i>r</i><sub>1</sub> = <i>y</i> − ŷ<sub>1</sub>",
            "Árvore <i>M</i>\najusta <i>r</i><sub><i>m</i>−1</sub>",
        ]
        xs = [-4.2, -0.1, 4.0]
        for idx, (x, lbl) in enumerate(zip(xs, markup_labels)):
            box = RoundedRectangle(width=3.0, height=1.05, corner_radius=0.12, color=ORANGE, fill_color="#382411", fill_opacity=0.92).move_to([x, -1.5, 0])
            tx = MarkupText(lbl, font_size=17, color=WHITE).move_to(box)
            gb_nodes.add(VGroup(box, tx))
            if idx > 0:
                arr = Arrow(gb_nodes[idx - 1].get_right(), box.get_left(), buff=0.12, color=YELLOW, stroke_width=5)
                gb_arrows.add(arr)

        nan_badge = RoundedRectangle(width=12.6, height=0.68, corner_radius=0.12, color=PURPLE, fill_color="#241638", fill_opacity=0.92).to_edge(DOWN, buff=0.20)
        nan_txt = MarkupText(
            "<b>Vantagem na UTI:</b> exames não colhidos (dados ausentes) viram ramo próprio • ŷ = σ(Σ η·<i>f</i><sub><i>m</i></sub>(<i>x</i>))",
            font_size=16,
            color=WHITE,
        ).move_to(nan_badge)

        self.play(FadeIn(gb_tag), FadeIn(gb_nodes[0]), run_time=0.9)
        self.play(GrowArrow(gb_arrows[0]), FadeIn(gb_nodes[1]), run_time=1.0)
        self.play(GrowArrow(gb_arrows[1]), FadeIn(gb_nodes[2]), run_time=1.0)
        self.wait(0.8)
        self.play(FadeIn(nan_badge), Write(nan_txt), run_time=1.1)
        self.wait(2.8)


class CausalGruVsTcn(Scene):
    """Animates strictly causal sequential processing in Causal GRU vs Causal Dilated TCN."""

    def construct(self) -> None:
        title = Text("Deep Learning Sequencial Causal (t' ≤ t)", font_size=31, weight=BOLD, color=WHITE).to_edge(UP, buff=0.32)
        subtitle = MarkupText(
            "Previsão na hora <i>t</i> depende apenas do presente e do passado (zero vazamento do futuro)",
            font_size=18,
            color=LIGHT_GRAY,
        ).next_to(title, DOWN, buff=0.12)
        self.play(Write(title), FadeIn(subtitle), run_time=1.0)

        # Shared timeline 1..8
        xs = np.linspace(-4.8, 4.8, 8)
        # Top: Causal GRU
        gru_lbl = MarkupText("<b>Causal GRU:</b> estado oculto <i>h</i><sub>t</sub> propaga estritamente para a direita", font_size=19, color=TEAL).move_to([-1.2, 2.25, 0])
        gru_cells = VGroup()
        gru_arrows = VGroup()
        for i, x in enumerate(xs):
            c = RoundedRectangle(width=0.92, height=0.68, corner_radius=0.1, color=TEAL if i < 6 else GRAY, fill_color="#12313b", fill_opacity=0.9).move_to([x, 1.0, 0])
            tx = MarkupText(f"<i>h</i><sub>{i+1}</sub>", font_size=19, color=WHITE).move_to(c)
            gru_cells.add(VGroup(c, tx))
            if i > 0 and i < 6:
                gru_arrows.add(Arrow(gru_cells[i - 1].get_right(), c.get_left(), buff=0.06, color=YELLOW, stroke_width=4))

        target_tag = MarkupText("Alvo: <i>t</i> = 6", font_size=16, color=GOLD).next_to(gru_cells[5], UP, buff=0.18).shift(LEFT * 0.25)
        future_tag = MarkupText("Futuro (bloqueado)", font_size=16, color=RED).next_to(VGroup(gru_cells[6], gru_cells[7]), UP, buff=0.18).shift(RIGHT * 0.45)

        self.play(FadeIn(gru_lbl), FadeIn(gru_cells), FadeIn(target_tag), FadeIn(future_tag), run_time=1.1)
        for arr in gru_arrows:
            self.play(GrowArrow(arr), run_time=0.35)
        self.play(Indicate(gru_cells[5], color=GOLD), run_time=0.7)
        self.wait(0.9)

        # Bottom: Causal Dilated TCN
        tcn_lbl = MarkupText("<b>Causal TCN:</b> convoluções 1D com <i>padding</i> à esquerda e dilatação <i>d</i> = 1, 2, 4", font_size=19, color=ORANGE).move_to([-0.8, -0.15, 0])
        in_nodes = VGroup()
        mid_nodes = VGroup()
        out_node = RoundedRectangle(width=1.35, height=0.72, corner_radius=0.1, color=GOLD, fill_color="#382c0e", fill_opacity=0.95).move_to([xs[5], -2.65, 0])
        out_tx = MarkupText("ŷ<sub>6</sub>", font_size=21, color=GOLD).move_to(out_node)

        for i, x in enumerate(xs):
            nd = RoundedRectangle(width=0.92, height=0.62, corner_radius=0.08, color=BLUE if i < 6 else GRAY, fill_color="#142942", fill_opacity=0.9).move_to([x, -0.95, 0])
            tx = MarkupText(f"<i>x</i><sub>{i+1}</sub>", font_size=18, color=WHITE).move_to(nd)
            in_nodes.add(VGroup(nd, tx))

        for i in [1, 3, 5]:
            md = RoundedRectangle(width=1.0, height=0.62, corner_radius=0.08, color=ORANGE, fill_color="#3b2310", fill_opacity=0.9).move_to([xs[i], -1.8, 0])
            mtx = MarkupText(f"<i>z</i><sub>{i+1}</sub>", font_size=18, color=WHITE).move_to(md)
            mid_nodes.add(VGroup(md, mtx))

        conns1 = VGroup(
            Line(in_nodes[0].get_bottom(), mid_nodes[0].get_top(), color=ORANGE, stroke_width=4),
            Line(in_nodes[1].get_bottom(), mid_nodes[0].get_top(), color=ORANGE, stroke_width=4),
            Line(in_nodes[2].get_bottom(), mid_nodes[1].get_top(), color=ORANGE, stroke_width=4),
            Line(in_nodes[3].get_bottom(), mid_nodes[1].get_top(), color=ORANGE, stroke_width=4),
            Line(in_nodes[4].get_bottom(), mid_nodes[2].get_top(), color=ORANGE, stroke_width=4),
            Line(in_nodes[5].get_bottom(), mid_nodes[2].get_top(), color=ORANGE, stroke_width=4),
        )
        conns2 = VGroup(
            Line(mid_nodes[0].get_bottom(), out_node.get_top(), color=GOLD, stroke_width=5),
            Line(mid_nodes[1].get_bottom(), out_node.get_top(), color=GOLD, stroke_width=5),
            Line(mid_nodes[2].get_bottom(), out_node.get_top(), color=GOLD, stroke_width=5),
        )

        self.play(FadeIn(tcn_lbl), FadeIn(in_nodes), run_time=0.9)
        self.play(Create(conns1), FadeIn(mid_nodes), run_time=1.0)
        self.play(Create(conns2), FadeIn(out_node), FadeIn(out_tx), run_time=1.0)
        self.play(Indicate(out_node, color=YELLOW), run_time=0.7)
        self.wait(2.8)
