"""Interactive timeline of the vehicle events and eHMI states in a trial (for the README).

Event times are those of the experiment (human_analysis/utils/vehicle_events.py). Run from the repository folder:
    uv run python media/make_timeline.py
Writes figures/vehicle_event_timeline.html (Plotly embedded) and .png.
"""
import plotly.graph_objects as go

# (row, phase, start s, end s, colour, hover text)
PHASES = [
    ("Yielding AV", "Approach", 0.00, 5.76, "#9aa5b1", "Approaching"),
    ("Yielding AV", "Braking", 5.76, 11.00, "#f2a541", "Braking over 40 m in 5.24 s, from 43 m before the first position"),
    ("Yielding AV", "Standstill", 11.00, 14.00, "#d1495b", "Standing still 3 m before the first position for 3.00 s"),
    ("Yielding AV", "Drive-off", 14.00, 18.00, "#66a182", "Driving off; passes the first position at 14.92 s; trial ends at 18 s"),
    ("eHMI (yielding, eHMI on)", "Steady", 0.00, 5.76, "#00c8c8", "Steady cyan light bar"),
    ("eHMI (yielding, eHMI on)", "Animation", 5.76, 14.00, "#007a7a", "Animation moving inwards from both ends"),
    ("eHMI (yielding, eHMI on)", "Steady", 14.00, 18.00, "#00c8c8", "Steady cyan light bar"),
    ("Non-yielding AV", "Driving", 0.00, 11.00, "#9aa5b1", "Does not slow down; passes the pedestrians at 50 km/h; trial ends at 11 s"),
    ("eHMI (non-yielding, eHMI on)", "Steady", 0.00, 11.00, "#00c8c8", "Steady cyan light bar throughout"),
]
ROWS = ["eHMI (non-yielding, eHMI on)", "Non-yielding AV", "eHMI (yielding, eHMI on)", "Yielding AV"]

EVENTS = [
    ("Yielding AV", 5.76, "Braking onset"),
    ("Yielding AV", 11.00, "Standstill"),
    ("Yielding AV", 14.00, "Drive-off"),
    ("Yielding AV", 14.92, "Passes first position"),
    ("Non-yielding AV", 9.58, "Passes first position"),
]

fig = go.Figure()
shown = set()
for row, phase, t0, t1, colour, text in PHASES:
    fig.add_trace(go.Bar(
        y=[row], x=[t1 - t0], base=[t0], orientation="h", marker_color=colour,
        name=phase, legendgroup=phase, showlegend=False,
        hovertemplate=f"<b>{phase}</b><br>{t0:.2f}–{t1:.2f} s<br>{text}<extra></extra>",
        text=phase, textposition="inside", insidetextanchor="middle",
    ))
    shown.add(phase)
fig.add_trace(go.Scatter(
    y=[e[0] for e in EVENTS], x=[e[1] for e in EVENTS], mode="markers",
    marker=dict(symbol="line-ns-open", size=28, color="black", line=dict(width=2)),
    name="Event", showlegend=False, hovertemplate="<b>%{customdata}</b><br>%{x:.2f} s<extra></extra>",
    customdata=[e[2] for e in EVENTS],
))
fig.update_layout(
    template="plotly_white", barmode="overlay", height=300, width=1000,
    font=dict(family="Open Sans, verdana, arial, sans-serif", size=13),
    xaxis=dict(title="Time after the start of the trial (s)", range=[0, 18.2], dtick=1),
    yaxis=dict(categoryorder="array", categoryarray=ROWS),
    margin=dict(l=10, r=10, t=10, b=10),
    uniformtext=dict(minsize=10, mode="hide"),
)
fig.write_html("figures/vehicle_event_timeline.html", include_plotlyjs=True)
fig.write_image("figures/vehicle_event_timeline.png", scale=2)
print("written")
