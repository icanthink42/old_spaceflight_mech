import json
import sys

import matplotlib.pyplot as plt
import numpy as np
from numpy.linalg import norm
from pandas import DataFrame
from scipy.integrate import solve_ivp

from equations import Orbit

fig = plt.figure()

with open(sys.argv[1]) as f:
    config = json.load(f)

if config["numerical_output_parameters"] == "all":
    config["numerical_output_parameters"] = [
        "Name",
        "Time",
        "R From Planet",
        "R",
        "Rx",
        "Ry",
        "Rz",
        "Vx",
        "Vy",
        "Vz",
    ]
if config["kepler_output_parameters"] == "all":
    config["kepler_output_parameters"] = [
        "Name",
        "Apoapsis From Planet",
        "Periapsis From Planet",
        "Apoapsis",
        "Periapsis",
        "Eccentricity",
        "Semi-Major Axis",
        "Energy",
    ]

r0 = np.array(config["r0"])
v0 = np.array(config["v0"])
mass = config["mass"]
mu = config["mu"]
planet_radius = config["planet_radius"]

thetas = np.linspace(0, 2 * np.pi, 1000)
initial_orbit = Orbit(r0, v0, mu)
end_time = initial_orbit.period

# Numerical Solution
state0 = np.array([*r0, *v0])
tspan = [0, np.inf]

finished_burn_orbit = []
finished_burns = []


def f_burn(t, state):
    global end_time
    f_net = np.array([0, 0, 0])
    for burn in config["burns"]:
        if t > burn["t0"] and t < burn["tf"]:
            match burn["type"]:
                case "xyz":
                    f_net += np.array(burn["force"])
        if t >= burn["tf"] and burn not in finished_burns:
            finished_burns.append(burn)
            orbit = Orbit(state[:3], state[3:], mu)
            end_time += orbit.period
            finished_burn_orbit.append((burn, orbit))
    return f_net


def f_g(state):
    r = state[:3]
    mag = mu * mass / (norm(r) ** 2)
    return -mag * r / norm(r)


for burn in config["burns"]:
    if end_time < burn["tf"]:
        end_time = burn["tf"]


def end_time_event(t, _):
    return end_time - t


def end_force_event(_, state):
    g = f_g(state) / mass
    return norm(g) - 1e-3


end_time_event.terminal = True
end_force_event.terminal = True


def state_update(t, state):
    a = (f_g(state) + f_burn(t, state)) / mass
    return [
        state[3],
        state[4],
        state[5],
        a[0],
        a[1],
        a[2],
    ]


s = solve_ivp(
    state_update, tspan, state0, events=[end_time_event, end_force_event], max_step=2
)

numerical_plot = fig.add_subplot(122, projection="3d")
numerical_plot.plot(*s.y[:3], color=config["orbit_color"])

u = np.linspace(0, 2 * np.pi, 100)
v = np.linspace(0, np.pi, 100)
earth_x = planet_radius * np.outer(np.cos(u), np.sin(v))
earth_y = planet_radius * np.outer(np.sin(u), np.sin(v))
earth_z = planet_radius * np.outer(np.ones(np.size(u)), np.cos(v))

numerical_plot.plot_wireframe(earth_x, earth_y, earth_z, color=config["planet_color"])
lim = (numerical_plot.get_xlim(), numerical_plot.get_ylim(), numerical_plot.get_zlim())
max = 0
max_i = 0
for i in range(len(lim)):
    if max < abs(lim[i][1] - lim[i][0]):
        max = abs(lim[i][1] - lim[i][0])
        max_i = i

numerical_plot.set_xlim(lim[max_i])
numerical_plot.set_ylim(lim[max_i])
numerical_plot.set_zlim(lim[max_i])

ap = 0
ap_time = 0
pe = np.inf
pe_time = 0
y_t = s.y.T
time_logs_matrix = []
for i in range(len(y_t)):
    r = y_t[i][:3]
    v = y_t[i][3:]
    if norm(r) > ap:
        ap = norm(r)
        ap_time = s.t[i]
    if norm(r) < pe:
        pe = norm(r)
        pe_time = s.t[i]

config["time_logs"]["Apoapsis"] = ap_time
config["time_logs"]["Periapsis"] = pe_time
for burn in config["burns"]:
    config["time_logs"][burn["name"] + " t0"] = burn["t0"]
    config["time_logs"][burn["name"] + " tf"] = burn["tf"]

for i in range(len(y_t)):
    r = y_t[i][:3]
    v = y_t[i][3:]
    for name, time in config["time_logs"].items():
        if s.t[i] >= time and (i == 0 or s.t[i - 1] < time):
            numerical_plot.text(*r, name)
            matrix_row = []
            for param in config["numerical_output_parameters"]:
                match param:
                    case "Name":
                        matrix_row.append(name)
                    case "Time":
                        matrix_row.append(time)
                    case "R From Planet":
                        matrix_row.append(norm(r) - planet_radius)
                    case "R":
                        matrix_row.append(norm(r))
                    case "Rx":
                        matrix_row.append(r[0])
                    case "Ry":
                        matrix_row.append(r[1])
                    case "Rz":
                        matrix_row.append(r[2])
                    case "Vx":
                        matrix_row.append(v[0])
                    case "Vy":
                        matrix_row.append(v[1])
                    case "Vz":
                        matrix_row.append(v[2])
                    case _:
                        raise Exception(f"Unknown output parameter {param}")

            time_logs_matrix.append(matrix_row)


time_logs_dataframe = DataFrame(
    time_logs_matrix,
    columns=config["numerical_output_parameters"],
)

# Keplar Solution
polar_plot = fig.add_subplot(121, polar=True)
polar_plot.plot(
    thetas, initial_orbit.r(thetas), color=config["orbit_color"], label="Initial Orbit"
)
for burn, orbit in finished_burn_orbit:
    print(orbit.r(thetas))
    polar_plot.plot(thetas, orbit.r(thetas), label=burn["name"])
polar_plot.legend()
polar_plot.plot(
    thetas, np.ones_like(thetas) * planet_radius, color=config["planet_color"]
)


print("*** Numerical Solver Data ***")
print(time_logs_dataframe)

print("\n*** Kepler Data ***")

finished_burn_orbit.insert(0, ({"name": "Initial Orbit"}, initial_orbit))
kepler_data_matrix = []
for burn, orbit in finished_burn_orbit:
    matrix_row = []
    for param in config["kepler_output_parameters"]:
        match param:
            case "Name":
                matrix_row.append(burn["name"])
            case "Apoapsis From Planet":
                matrix_row.append(orbit.ap - planet_radius)
            case "Periapsis From Planet":
                matrix_row.append(orbit.pe - planet_radius)
            case "Apoapsis":
                matrix_row.append(orbit.ap)
            case "Periapsis":
                matrix_row.append(orbit.pe)
            case "Eccentricity":
                matrix_row.append(norm(orbit.e))
            case "Semi-Major Axis":
                matrix_row.append(orbit.a)
            case "Energy":
                matrix_row.append(orbit.energy)
            case _:
                raise Exception(f"Unknown output parameter {param}")
    kepler_data_matrix.append(matrix_row)


print(
    DataFrame(
        kepler_data_matrix,
        columns=config["kepler_output_parameters"],
    )
)
plt.show()
