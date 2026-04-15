import streamlit as st
import numpy as np
import json
import plotly.graph_objects as go
import plotly.express as px
from scipy.optimize import linprog

# ------------------------------------------------------------------
# APP CONFIG & THEME
# ------------------------------------------------------------------
st.set_page_config(
    page_title="Cyber Defense Lab | Analytical Suite",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;700&family=JetBrains+Mono&display=swap');
    :root {
        --primary: #00f2ff; --secondary: #7000ff; --bg: #020617;
    }
    .stApp { background-color: var(--bg); color: #e2e8f0; }
    html, body, [class*="css"] { font-family: 'Outfit', sans-serif; }
    .stMetric { background: rgba(30, 41, 59, 0.7); border-left: 4px solid var(--primary); padding: 15px; border-radius: 8px; }
    .main-header { font-size: 3rem; font-weight: 800; background: linear-gradient(90deg, #fff, var(--primary)); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
</style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------
# ANALYTICAL ENGINE
# ------------------------------------------------------------------
class GameEngine:
    def __init__(self, data_path, asset_val, skilled_prob):
        with open(data_path, 'r') as f:
            self.data = json.load(f)
        self.asset_val = asset_val
        self.skilled_prob = skilled_prob
        self.def_strats = ["High Security", "Medium Security", "Low Security"]
        self.att_strats = [v['attack_type'] for v in self.data['vulnerabilities']]
        self.n_def = len(self.def_strats)
        self.n_att = len(self.att_strats)
        self._calculate_payoffs()

    def _calculate_payoffs(self, override_asset=None):
        val = override_asset if override_asset is not None else self.asset_val
        def_matrix = np.zeros((self.n_def, self.n_att))
        att_matrix = np.zeros((self.n_def, self.n_att))
        logic_audit = []

        for j, vuln in enumerate(self.data['vulnerabilities']):
            vuln_logic = []
            raw_impact = vuln['cvss_metrics']['impact'] * (val / 10)
            
            for i, d_strat in enumerate(self.def_strats):
                p_success = round(1.0 - vuln['effectiveness'][d_strat], 3)
                dm = -(p_success * raw_impact + vuln['defender_costs'][d_strat])
                am = (p_success * raw_impact - vuln['attacker_cost'])
                def_matrix[i, j] = dm
                att_matrix[i, j] = am
                vuln_logic.append(f"<b>{d_strat} vs {vuln['attack_type']}</b><br>• Impact: ${raw_impact:.1f}M<br>• Payoff: {dm:.1f}")
            logic_audit.append(vuln_logic)
        
        if override_asset is None:
            self.def_matrix, self.att_matrix, self.logic_audit = def_matrix, att_matrix, logic_audit
        return def_matrix, att_matrix

    def solve_pure_nash(self):
        nes = []
        for i in range(self.n_def):
            for j in range(self.n_att):
                if all(self.def_matrix[i, j] >= self.def_matrix[ip, j] for ip in range(self.n_def)) and \
                   all(self.att_matrix[i, j] >= self.att_matrix[i, jp] for jp in range(self.n_att)):
                    nes.append((i, j))
        return nes

    def solve_mixed_nash(self):
        """Zero-Sum Mixed Strategy Approximation (Both Perspectives)."""
        # 1. Defender Optimization
        A = self.def_matrix
        res_d = linprog(np.array([0, 0, 0, -1]), A_ub=np.column_stack((-A.T, np.ones(self.n_att))), b_ub=np.zeros(self.n_att), A_eq=[[1, 1, 1, 0]], b_eq=[1], bounds=[(0, 1), (0, 1), (0, 1), (None, None)], method='highs')
        
        # 2. Attacker Optimization
        At = self.att_matrix
        res_a = linprog(np.array([0, 0, 0, -1]), A_ub=np.column_stack((-At, np.ones(self.n_def))), b_ub=np.zeros(self.n_def), A_eq=[[1, 1, 1, 0]], b_eq=[1], bounds=[(0, 1), (0, 1), (0, 1), (None, None)], method='highs')
        
        d_mixed = res_d.x[:3] if res_d.success else [0.33, 0.33, 0.34]
        a_mixed = res_a.x[:3] if res_a.success else [0.33, 0.33, 0.34]
        return d_mixed, a_mixed, -res_d.fun

    def solve_stackelberg(self):
        best_d, li, fi = -np.inf, 0, 0
        comparisons = []
        for i in range(self.n_def):
            br_j = np.argmax(self.att_matrix[i, :])
            current_def_payoff = self.def_matrix[i, br_j]
            comparisons.append(current_def_payoff)
            if current_def_payoff > best_d:
                best_d, li, fi = current_def_payoff, i, br_j
        return li, fi, comparisons

    def solve_bayesian(self):
        types = self.data['global_parameters']['attacker_types']
        expected_utilities = []
        for i in range(self.n_def):
            # Pro APT response
            pro_br = np.argmax(self.att_matrix[i, :] * types['Professional APT']['benefit_multiplier'])
            # Kiddie response
            sk_br = np.argmax(self.att_matrix[i, :] * types['Script Kiddie']['benefit_multiplier'])
            
            avg = self.skilled_prob * self.def_matrix[i, pro_br] + (1 - self.skilled_prob) * self.def_matrix[i, sk_br]
            expected_utilities.append(avg)
        return np.argmax(expected_utilities), expected_utilities

    def decision_logic(self):
        row_mins = np.min(self.def_matrix, axis=1)
        row_maxes = np.max(self.def_matrix, axis=1)
        row_avgs = np.mean(self.def_matrix, axis=1)
        col_maxes = np.max(self.def_matrix, axis=0)
        regret_matrix = col_maxes - self.def_matrix
        max_regrets = np.max(regret_matrix, axis=1)
        return {
            "Maximin": (self.def_strats[np.argmax(row_mins)], "Safest choice."),
            "Maximax": (self.def_strats[np.argmax(row_maxes)], "Optimistic choice."),
            "Laplace": (self.def_strats[np.argmax(row_avgs)], "Neutral choice."),
            "Minimax Regret": (self.def_strats[np.argmin(max_regrets)], "Least disappointment.")
        }

# ------------------------------------------------------------------
# UI LAYER
# ------------------------------------------------------------------
st.markdown('<div class="main-header">🛡️ Cyber Defense Commander</div>', unsafe_allow_html=True)
st.markdown("---")

with st.sidebar:
    st.header("⚙️ Strategy Controller")
    preset = st.selectbox("Strategic Presets", ["General", "High Stakes", "Low Resource"])
    
    # Presets
    def_asset, def_prob = 100, 0.5
    if preset == "High Stakes": def_asset, def_prob = 400, 0.8
    elif preset == "Low Resource": def_asset, def_prob = 60, 0.3

    asset_val = st.slider("Organizational Asset Value", 10, 500, def_asset)
    skilled_prob = st.slider("APT Probability", 0.0, 1.0, def_prob)
    st.markdown("---")
    st.info("Use the sidebar to adjust organizational risk levels in real-time.")

# Engine Run
engine = GameEngine("data/vulnerabilities.json", asset_val, skilled_prob)
pure_nes = engine.solve_pure_nash()
d_mixed, a_mixed, game_val = engine.solve_mixed_nash()
st_lead, st_foll, st_comps = engine.solve_stackelberg()
bay_best, bay_utils = engine.solve_bayesian()

# Top KPI Metrics
c1, c2, c3, c4 = st.columns(4)
c1.metric("Risk Exposure", f"${asset_val}M")
c2.metric("Leader Choice", engine.def_strats[st_lead])
c3.metric("Bayesian Optimal", engine.def_strats[bay_best])
c4.metric("Game Value", f"{game_val:.1f}")

st.markdown("---")

# MAIN SECTIONS
t1, t2, t3, t4, t5 = st.tabs(["📊 Strategic Matrix", "🧠 Behavioral Analysis", "📐 Decision Heuristics", "📈 Sensitivity Analysis", "📚 Methodology"])

with t1:
    st.subheader("General-Sum Payoff Visualization")
    z_def = engine.def_matrix
    anno = [[("⭐ " if (i, j) in pure_nes else "") + f"[{z_def[i,j]:.0f}, {engine.att_matrix[i,j]:.0f}]" for j in range(engine.n_att)] for i in range(engine.n_def)]
    fig = go.Figure(data=go.Heatmap(
        z=z_def, x=engine.att_strats, y=engine.def_strats, colorscale='GnBu', text=anno, texttemplate="%{text}",
        hoverinfo='text', hovertext=np.array(engine.logic_audit).T.tolist(), showscale=True
    ))
    fig.update_layout(height=450, font=dict(color="white"), paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
    st.plotly_chart(fig, use_container_width=True)

with t2:
    cc1, cc2 = st.columns(2)
    with cc1:
        st.subheader("Stackelberg (Leader-Follower)")
        st.write(f"Organization commits to **{engine.def_strats[st_lead]}**.")
        fig_st = px.bar(x=engine.def_strats, y=st_comps, color=engine.def_strats, labels={'x': 'Strategy', 'y': 'Payoff'}, title="Anticipated Outcomes for Proactive Commitment", color_discrete_sequence=px.colors.sequential.GnBu)
        fig_st.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color="white"))
        st.plotly_chart(fig_st, use_container_width=True)
    
    with cc2:
        st.subheader("Bayesian Expected Utility")
        st.write(f"Assuming p(APT)={skilled_prob}, the optimal defense posture is **{engine.def_strats[bay_best]}**.")
        fig_bay = px.bar(x=engine.def_strats, y=bay_utils, color=engine.def_strats, labels={'x': 'Strategy', 'y': 'Exp Utility'}, title="Behavioral Analysis under Uncertainty", color_discrete_sequence=px.colors.sequential.GnBu)
        fig_bay.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color="white"))
        st.plotly_chart(fig_bay, use_container_width=True)
    
    st.markdown("---")
    st.subheader("🌀 Duel Matrix Mixed Strategy (Nash Equilibrium)")
    st.write("If pure strategies are too predictable, players should follow these probability distributions to protect their interests.")
    
    ma_col1, ma_col2 = st.columns(2)
    with ma_col1:
        st.write("**Defender Optimal Distribution**")
        d_mixed_data = {"Security Posture": engine.def_strats, "Assignment Probability": [f"{p*100:.1f}%" for p in d_mixed]}
        st.table(d_mixed_data)
        
    with ma_col2:
        st.write("**Attacker Optimal Distribution**")
        a_mixed_data = {"Attack Target": engine.att_strats, "Infiltration Probability": [f"{p*100:.1f}%" for p in a_mixed]}
        st.table(a_mixed_data)

with t3:
    st.subheader("Non-Game Theoretic Frameworks")
    da_results = engine.decision_logic()
    da_cols = st.columns(4)
    colors = ["#38bdf8", "#4ade80", "#fbbf24", "#f87171"]
    for i, (key, value) in enumerate(da_results.items()):
        with da_cols[i]:
            st.markdown(f'<div style="background:{colors[i]}; color:#000; padding:15px; border-radius:10px; min-height:120px"><h4 style="margin:0">{key}</h4><p style="font-size:1.3rem; font-weight:bold; margin:5px 0">{value[0]}</p><small>{value[1]}</small></div>', unsafe_allow_html=True)

with t4:
    st.subheader("Sensitivity Analysis: Asset Impact")
    asset_range = np.linspace(10, 500, 20)
    sensitivity_results = {s: [] for s in engine.def_strats}
    for a in asset_range:
        dm, am = engine._calculate_payoffs(override_asset=a)
        for i, s in enumerate(engine.def_strats):
            br_j = np.argmax(am[i, :])
            sensitivity_results[s].append(dm[i, br_j])
    fig_sens = go.Figure()
    for s in engine.def_strats:
        fig_sens.add_trace(go.Scatter(x=asset_range, y=sensitivity_results[s], name=s, mode='lines'))
    fig_sens.update_layout(xaxis_title="Asset Value ($M)", yaxis_title="Loss Magnitude", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color="white"))
    st.plotly_chart(fig_sens, use_container_width=True)

with t5:
    st.subheader("Methodology & Mathematical Context")
    st.write("**Pure & Mixed Nash:** Stable strategic positions.")
    st.write("**Stackelberg:** Proactive leader-follower protection.")
    st.write("**Bayesian:** Decision making under skill uncertainty.")
    st.write("**Zero-Sum vs General-Sum:** We use General-Sum for realistic cost-benefit modeling.")

st.markdown("---")
st.caption("Ver 4.1 | Restored Visual Core | Project Lead: Cybersecurity Lab")
