import streamlit as st
import numpy as np
import sympy as sp
import matplotlib.pyplot as plt

st.set_page_config(page_title="Error Analysis Tool", layout="wide")

st.title("Error Analysis Tool – Integration & ODE")

# ────────────────────────────────────────────────
#                Function Input Section
# ────────────────────────────────────────────────
with st.sidebar:
    st.header("Function Settings")
    func_input = st.text_input("Enter function f(x)", "sin(x)", help="Examples: sin(x), x**2, exp(x)/2, cos(2*x)+1")
    a = st.number_input("Lower limit (a)", value=0.0)
    b = st.number_input("Upper limit (b)", value=np.pi)
    n = st.slider("Number of sub-intervals (n)", 2, 200, 20, step=2)

try:
    x = sp.symbols('x')
    func = sp.sympify(func_input)
    f = sp.lambdify(x, func, modules=['numpy', 'sympy'])

    # Exact integral
    exact_expr = sp.integrate(func, (x, a, b))
    exact_value = float(exact_expr.evalf())
except Exception as e:
    st.error(f"Invalid function or cannot integrate symbolically.\nError: {e}")
    st.stop()

# ────────────────────────────────────────────────
#               Trapezoidal Rule
# ────────────────────────────────────────────────
h = (b - a) / n
x_vals = np.linspace(a, b, n + 1)

try:
    y_vals = f(x_vals)
except Exception as e:
    st.error(f"Function evaluation failed.\n{e}")
    st.stop()

trap_value = (h/2) * (y_vals[0] + 2 * np.sum(y_vals[1:-1]) + y_vals[-1])

abs_error_trap = abs(exact_value - trap_value)
rel_error_trap = abs_error_trap / abs(exact_value) if exact_value != 0 else float('nan')
perc_error_trap = rel_error_trap * 100

# ────────────────────────────────────────────────
#               Results – Integration
# ────────────────────────────────────────────────
st.subheader("Trapezoidal Rule Results")

col1, col2, col3 = st.columns(3)
col1.metric("Exact Value", f"{exact_value:.8f}")
col2.metric("Trapezoidal", f"{trap_value:.8f}")
col3.metric("Abs. Error", f"{abs_error_trap:.2e}")

st.write(f"**Relative Error**: {rel_error_trap:.2e}  →  **Percentage**: {perc_error_trap:.6f}%")

# Plot function + approximation
fig, ax = plt.subplots(figsize=(10, 5))
xx = np.linspace(a, b, 1000)
ax.plot(xx, f(xx), label="Exact function", lw=2, alpha=0.8)
ax.plot(x_vals, y_vals, 'o-', color='orange', label="Trapezoidal points", markersize=5)
ax.fill_between(x_vals, y_vals, alpha=0.15, color='orange')
ax.legend()
ax.grid(True, alpha=0.3)
st.pyplot(fig)

# ────────────────────────────────────────────────
#           Convergence Plot (multiple n)
# ────────────────────────────────────────────────
st.subheader("Convergence Behavior (Trapezoidal)")

n_list = [4, 8, 16, 32, 64, 128]
errors = []

for ni in n_list:
    hi = (b - a) / ni
    xi = np.linspace(a, b, ni + 1)
    yi = f(xi)
    val = (hi/2) * (yi[0] + 2*np.sum(yi[1:-1]) + yi[-1])
    errors.append(abs(exact_value - val))

fig_conv, ax_conv = plt.subplots(figsize=(9, 5))
ax_conv.loglog(n_list, errors, 'o-', linewidth=2, markersize=8)
ax_conv.set_xlabel("Number of intervals (n)")
ax_conv.set_ylabel("Absolute Error")
ax_conv.set_title("Log-Log Convergence Plot (should be ~O(1/n²))")
ax_conv.grid(True, which="both", ls="--", alpha=0.5)
st.pyplot(fig_conv)

# ────────────────────────────────────────────────
#               Simpson's Rule (only even n)
# ────────────────────────────────────────────────
st.subheader("Trapezoidal vs Simpson's 1/3 Rule")

n_sim = max(n // 2 * 2, 2)  # force even
h_sim = (b - a) / n_sim
x_sim = np.linspace(a, b, n_sim + 1)
y_sim = f(x_sim)

trap_sim = (h_sim/2) * (y_sim[0] + 2*np.sum(y_sim[1:-1]) + y_sim[-1])

simpson_sum = y_sim[0] + y_sim[-1] + 4*np.sum(y_sim[1:-1:2]) + 2*np.sum(y_sim[2:-2:2])
simpson_val = (h_sim/3) * simpson_sum

err_trap = abs(exact_value - trap_sim)
err_simp = abs(exact_value - simpson_val)

c1, c2 = st.columns(2)
c1.metric("Trapezoidal", f"{trap_sim:.8f}", delta=f"Error: {err_trap:.2e}")
c2.metric("Simpson's 1/3", f"{simpson_val:.8f}", delta=f"Error: {err_simp:.2e}")

# Bar chart
fig_bar, ax_bar = plt.subplots(figsize=(6,4))
methods = ['Trapezoidal', "Simpson's"]
errors_bar = [err_trap, err_simp]
ax_bar.bar(methods, errors_bar, color=['#ff9800', '#4caf50'])
ax_bar.set_ylabel("Absolute Error")
ax_bar.set_title(f"Comparison (n = {n_sim})")
st.pyplot(fig_bar)

# ────────────────────────────────────────────────
#               Euler Method – dy/dx = y example
# ────────────────────────────────────────────────
st.markdown("---")
st.subheader("Euler Method – Example: dy/dx = y , y(0) = 1")

colA, colB, colC = st.columns(3)
x0 = colA.number_input("x₀", value=0.0)
y0 = colB.number_input("y₀", value=1.0)
x_end = colC.number_input("x_end", value=2.0, min_value=x0)

h_ode = st.slider("Step size h (Euler)", 0.01, 0.5, 0.1, 0.01)

if x_end > x0:
    x_ode = np.arange(x0, x_end + h_ode/2, h_ode)  # +small bias to include endpoint
    y_euler = [y0]
    for _ in range(1, len(x_ode)):
        y_next = y_euler[-1] + h_ode * y_euler[-1]   # f(x,y) = y
        y_euler.append(y_next)

    y_exact_ode = np.exp(x_ode)

    err_final = abs(y_exact_ode[-1] - y_euler[-1])

    st.write(f"**Exact y({x_end:.2f})** = **{y_exact_ode[-1]:.8f}**")
    st.write(f"**Euler y({x_end:.2f})** = **{y_euler[-1]:.8f}**")
    st.write(f"**Absolute error** = **{err_final:.2e}**")

    fig_ode, ax_ode = plt.subplots(figsize=(10,5))
    ax_ode.plot(x_ode, y_exact_ode, label="exact: e^x", lw=2.2)
    ax_ode.plot(x_ode, y_euler, 'o--', label=f"Euler (h={h_ode})", color="crimson")
    ax_ode.legend()
    ax_ode.grid(True, alpha=0.3)
    st.pyplot(fig_ode)
else:
    st.info("Please set x_end > x₀")

st.caption("Note: This Euler part is fixed to dy/dx = y (exponential growth). If you want arbitrary f(x,y), let me know — we can extend it.")