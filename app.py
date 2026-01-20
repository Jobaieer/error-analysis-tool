import streamlit as st
import numpy as np
import sympy as sp
import matplotlib.pyplot as plt

st.title("Error Analysis Tool")

# User Input
func_input = st.text_input("Enter a function of x (e.g. sin(x))", "sin(x)")
a = st.number_input("Lower limit (a)", value=0.0)
b = st.number_input("Upper limit (b)", value=np.pi)
n = st.slider("Number of sub-intervals", 2, 100, 10)

x = sp.symbols('x')
func = sp.sympify(func_input)
f = sp.lambdify(x, func, 'numpy')

# Exact Solution
exact_value = sp.integrate(func, (x, a, b))
exact_value = float(exact_value)

# Trapezoidal Rule
h = (b - a) / n
x_vals = np.linspace(a, b, n+1)
y_vals = f(x_vals)

trap_value = (h/2) * (y_vals[0] + 2*sum(y_vals[1:-1]) + y_vals[-1])

# Error Calculation
absolute_error = abs(exact_value - trap_value)
relative_error = absolute_error / abs(exact_value)
percentage_error = relative_error * 100

# Display Results
st.subheader("Results")
st.write(f"Exact Value: {exact_value}")
st.write(f"Numerical Value (Trapezoidal): {trap_value}")
st.write(f"Absolute Error: {absolute_error}")
st.write(f"Relative Error: {relative_error}")
st.write(f"Percentage Error: {percentage_error}%")

# Visualization
fig, ax = plt.subplots()
ax.plot(x_vals, y_vals, label="Numerical Approximation")
xx = np.linspace(a, b, 1000)
ax.plot(xx, f(xx), '--', label="Exact Function")
ax.legend()
st.pyplot(fig)

st.subheader("Convergence Analysis")

n_values = [5, 10, 20, 40, 80]
errors = []

for ni in n_values:
    h_i = (b - a) / ni
    x_i = np.linspace(a, b, ni + 1)
    y_i = f(x_i)

    trap_i = (h_i / 2) * (y_i[0] + 2 * sum(y_i[1:-1]) + y_i[-1])
    error_i = abs(exact_value - trap_i)
    errors.append(error_i)

# Plot Error vs Number of Intervals
fig2, ax2 = plt.subplots()
ax2.plot(n_values, errors, marker='o')
ax2.set_xlabel("Number of Sub-Intervals (n)")
ax2.set_ylabel("Absolute Error")
ax2.set_title("Convergence Analysis")
st.pyplot(fig2)

st.subheader("Euler Method Error Analysis (ODE)")

# ODE Parameters
x0 = st.number_input("Initial x (x0)", value=0.0)
y0 = st.number_input("Initial y (y0)", value=1.0)
x_end = st.number_input("Final x", value=1.0)
h_ode = st.slider("Step size (h)", 0.01, 0.5, 0.1)

# Euler Method
x_vals_ode = np.arange(x0, x_end + h_ode, h_ode)
y_euler = [y0]

for i in range(1, len(x_vals_ode)):
    y_new = y_euler[-1] + h_ode * y_euler[-1]  # dy/dx = y
    y_euler.append(y_new)

# Exact Solution
y_exact = np.exp(x_vals_ode)

# Error
euler_error = np.abs(y_exact - y_euler)

# Display
st.write("Final Exact Value:", y_exact[-1])
st.write("Final Euler Value:", y_euler[-1])
st.write("Absolute Error:", euler_error[-1])

# Plot
fig3, ax3 = plt.subplots()
ax3.plot(x_vals_ode, y_exact, label="Exact Solution e^x")
ax3.plot(x_vals_ode, y_euler, 'o--', label="Euler Approximation")
ax3.legend()
st.pyplot(fig3)

st.subheader("Benchmarking: Trapezoidal vs Simpson")

n_bench = st.slider("Number of sub-intervals (even)", 2, 100, 10, step=2)

# Trapezoidal
h_b = (b - a) / n_bench
x_b = np.linspace(a, b, n_bench + 1)
y_b = f(x_b)

trap_b = (h_b / 2) * (y_b[0] + 2 * sum(y_b[1:-1]) + y_b[-1])
trap_error = abs(exact_value - trap_b)

# Simpson
simpson_sum = y_b[0] + y_b[-1]
simpson_sum += 4 * sum(y_b[1:-1:2])
simpson_sum += 2 * sum(y_b[2:-2:2])

simpson_b = (h_b / 3) * simpson_sum
simpson_error = abs(exact_value - simpson_b)

# Display
st.write("Exact Value:", exact_value)
st.write("Trapezoidal Value:", trap_b)
st.write("Trapezoidal Error:", trap_error)
st.write("Simpson Value:", simpson_b)
st.write("Simpson Error:", simpson_error)

# Bar Chart
fig4, ax4 = plt.subplots()
methods = ['Trapezoidal', 'Simpson']
errors = [trap_error, simpson_error]
ax4.bar(methods, errors)
ax4.set_ylabel("Absolute Error")
ax4.set_title("Benchmarking of Numerical Methods")
st.pyplot(fig4)