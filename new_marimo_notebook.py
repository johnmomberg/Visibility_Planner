# /// script
# requires-python = ">=3.15"
# dependencies = [
#     "marimo>=0.23.11",
# ]
# ///

import marimo

__generated_with = "0.25.2"
app = marimo.App()


@app.cell
def _():
    import src 
    import marimo as mo 



    return mo, src


@app.cell
def _():
    # # # observer = src.get_observer(observatory_name="Winer") 

    # observer = src.get_observer(lat_long_tuple=(51.2, -91.7), alias="Custom Name Here") 


    return


@app.cell
def _(mo, src):
    def format_observer_label(observer):
        return f"{observer.name}: {observer.coord_str} ({observer.timezone})"

    initial_observers = [
        src.get_observer(observatory_name="Winer"),
        src.get_observer(lat_long_tuple=(41.66, -91.53), alias="Iowa City"),
        src.get_observer(lat_long_tuple=(53.5, -113.5), alias="Edmonton"),
        src.get_observer(lat_long_tuple=(71.3, -156.8), alias="Northernmost point in NA"),
    ]

    get_observers, set_observers = mo.state(initial_observers)


    return format_observer_label, get_observers, set_observers


@app.cell
def _(format_observer_label, get_observers, mo):
    observer_options = {format_observer_label(obs): obs for obs in get_observers()}

    location_radio = mo.ui.radio(
        options=observer_options,
        label="### Choose observer location",
    )
    return (location_radio,)


@app.cell
def _(get_observers, mo):
    # Reference get_observers() so the accordion collapses again after submission
    _ = get_observers()

    name_form = (
        mo.md("{name}")
        .batch(
            name=mo.ui.text(
                label="Observatory name:",
                placeholder="e.g. 'VLA'",
            )
        )
        .form(submit_button_label="Add observer", clear_on_submit=True)
    )

    lat_lon_form = (
        mo.md(
            """
            {lat} (-90.0° to +90.0°)

            {lon} (-180.0° to +180.0°, west is negative)

            {alias}
            """
        )
        .batch(
            lat=mo.ui.number(
                start=-90.0,
                stop=90.0,
                step=0.01,
                label="Latitude:",
            ),
            lon=mo.ui.number(
                start=-180.0,
                stop=180.0,
                step=0.01,
                label="Longitude:",
            ),
            alias=mo.ui.text(
                label="Alias (optional):",
                placeholder="e.g. 'Custom Name'",
            ),
        )
        .form(submit_button_label="Add observer", clear_on_submit=True)
    )

    add_tabs = mo.ui.tabs(
        {
            "Lookup observatory name": name_form,
            "Enter lat/long value": lat_lon_form,
        },
        value="Lookup observatory name",
    )


    return add_tabs, lat_lon_form, name_form


@app.cell
def _(add_tabs, lat_lon_form, name_form, set_observers, src):

    # Cell 4 (replaces previous Cell 5)
    if add_tabs.value == "Lookup observatory name" and name_form.value is not None:
        name = name_form.value["name"].strip()
        if name:
            new_obs = src.get_observer(observatory_name=name)
            set_observers(lambda current: current + [new_obs])

    elif add_tabs.value == "Enter lat/long value" and lat_lon_form.value is not None:
        lat = lat_lon_form.value["lat"]
        lon = lat_lon_form.value["lon"]
        alias = lat_lon_form.value["alias"].strip() or None
        if lat is not None and lon is not None:
            new_obs = src.get_observer(lat_long_tuple=(lat, lon), alias=alias)
            set_observers(lambda current: current + [new_obs])

    return


@app.cell
def _(add_tabs, location_radio, mo):
    mo.vstack([
        location_radio, 
        mo.accordion(
            {"####Add a new observer": add_tabs},
            expanded=False,
        )
    ])

    return


@app.cell
def _(location_radio):
    print(location_radio.value)

    # To do: Add map next to the selector. Shows all of the options and the one that's selected appear bigger. 

    # Possible maps: 
    # Earth from all 4 angles, side-on 
    # Side-on centered on chosen guy 
    # Fully centered on chosen guy 
    # Zoom in on North America to see where the observatory is actually located 


    return


if __name__ == "__main__":
    app.run()
