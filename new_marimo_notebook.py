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
    # Imports 
    import src 

    import marimo as mo 

    import matplotlib.pyplot as plt 
    import numpy as np 

    import cartopy.crs as ccrs
    import cartopy.feature as cfeature



    return ccrs, cfeature, mo, np, plt, src


@app.cell
def _(mo, src):
    # 1: Set up initial list of observers 

    initial_observers = [
        src.get_observer(observatory_name="Winer"),
        src.get_observer(lat_long_tuple=(41.66, -91.53), alias="Iowa City"),
        src.get_observer(lat_long_tuple=(53.5, -113.5), alias="Edmonton"),
        src.get_observer(lat_long_tuple=(71.3, -156.8), alias="Northernmost point in North America"),
    ]

    get_observers, set_observers = mo.state(initial_observers)

    return get_observers, set_observers


@app.cell
def _(get_observers, mo):
    # 2: Create radio 

    def format_observer_label(observer):
        return f"{observer.name}: {observer.coord_str}"

    observer_options = {format_observer_label(obs): obs for obs in get_observers()}

    location_radio = mo.ui.radio(
        options=observer_options,
        label="### Choose observer location",
    )
    return (location_radio,)


@app.cell
def _(get_observers, mo):
    # 3: Create UI elements 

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
        .form(submit_button_label="Add location", clear_on_submit=True)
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
        .form(submit_button_label="Add location", clear_on_submit=True)
    )

    add_tabs = mo.ui.tabs(
        {
            "Look-up observatory name": name_form,
            "Enter latitude / longitude coordinates": lat_lon_form,
        },
        value="Lookup observatory name", 
        orientation="vertical",
    )

    return add_tabs, lat_lon_form, name_form


@app.cell
def _(add_tabs, lat_lon_form, name_form, set_observers, src):
    # 4: Create UI elements 

    if add_tabs.value == "Lookup observatory name" and name_form.value is not None:
        name = name_form.value["name"].strip()
        if name:
            new_obs = src.get_observer(observatory_name=name)
            set_observers(lambda current: current + [new_obs])

    elif add_tabs.value == "Enter latitude / longitude coordinates" and lat_lon_form.value is not None:
        lat = lat_lon_form.value["lat"]
        lon = lat_lon_form.value["lon"]
        alias = lat_lon_form.value["alias"].strip() or None
        if lat is not None and lon is not None:
            new_obs = src.get_observer(lat_long_tuple=(lat, lon), alias=alias)
            set_observers(lambda current: current + [new_obs])
    return


@app.cell
def _(ccrs, cfeature, get_observers, location_radio, np, plt):
    # 5: Define location plotting functions 

    def add_cartopy_features(ax, include_states=False): 

        # Ocean 
        ax.add_feature(
            cfeature.OCEAN,
            facecolor="#DCEAF2",
            zorder=0
        )

        # Land 
        ax.add_feature(
            cfeature.LAND,
            facecolor="#F1EEE5",
            edgecolor="#A6A39A",
            linewidth=0.4,
            zorder=1
        )

        # Coastline 
        ax.add_feature(
            cfeature.COASTLINE,
            edgecolor="#536575",
            linewidth=1.2,
            zorder=3
        )

        # Country borders 
        ax.add_feature(
            cfeature.BORDERS,
            edgecolor="tab:purple", 
            linewidth=1.2,
            linestyle="-",
            zorder=3
        )

        # State borders 
        if include_states: 
            ax.add_feature(
                cfeature.STATES,
                edgecolor="tab:green",
                linewidth=0.6,
                zorder=2
            )

        # Latitude/longitude lines
        ax.gridlines(
            crs=ccrs.PlateCarree(),
            color="#313131",
            linewidth=0.6,
            alpha=0.5,
            xlocs=range(-180, 151, 15),
            ylocs=range(-90, 91, 15),
            zorder=2
        )

        # Equator
        lon = np.linspace(-180, 180, 500)
        ax.plot(
            lon,
            np.zeros_like(lon),
            color="#C05A36",
            linewidth=1.5,
            linestyle="-",
            transform=ccrs.PlateCarree(),
            zorder=5
        )

        # Arctic Circle
        for lat in [66.56, -66.56]: 
            ax.plot(
                lon,
                np.full_like(lon, lat),
                color="#C05A36",
                linewidth=1.5,
                transform=ccrs.PlateCarree(),
                zorder=5
            )




    def add_observer_marker(ax, observer, color="red", size=30, zorder=10):

        if observer is None: 
            return 

        lat = observer.location.lat.deg
        lon = observer.location.lon.deg

        ax.scatter(
            lon,
            lat,
            color=color,
            edgecolor="black",
            s=size,
            transform=ccrs.PlateCarree(),
            zorder=zorder
        )






    def make_global_plot(ax, center_lat, center_lon):

        ax.projection = ccrs.Orthographic(
            central_latitude=center_lat,
            central_longitude=center_lon
        )

        ax.set_global()

        add_cartopy_features(ax)
        add_observer_marker(ax, observer) 

        all_observers = get_observers() 
        for unselected_observer in all_observers: 
            add_observer_marker(ax, unselected_observer, color="dodgerblue", size=15, zorder=9)




    def make_local_plot(ax, width_miles=1000, height_miles=1000):

        width = width_miles * 1609.344
        height = height_miles * 1609.344

        ax.set_xlim(-width / 2, width / 2)
        ax.set_ylim(-height / 2, height / 2)

        add_cartopy_features(ax, include_states=True)
        add_observer_marker(ax, observer) 

        all_observers = get_observers() 
        for unselected_observer in all_observers: 
            add_observer_marker(ax, unselected_observer, color="dodgerblue", size=15, zorder=9)





    def make_observatory_figure(
            observer, 
            global_center_lon=90,
            global_center_lat=0,
            width_miles=1000,
            height_miles=1000, 
        ):

        fig = plt.figure(figsize=(8, 4), facecolor="none")

        global_projection = ccrs.Orthographic(
            central_latitude=global_center_lat,
            central_longitude=global_center_lon
        )

        if observer is not None: 
            local_center_lat = observer.location.lat.deg
            local_center_lon = observer.location.lon.deg
            local_projection = ccrs.AzimuthalEquidistant(
                central_latitude=local_center_lat,
                central_longitude=local_center_lon, 
            )
            axes = [
                fig.add_subplot(1, 2, 1, projection=global_projection),
                fig.add_subplot(1, 2, 2, projection=local_projection)
            ]
        else: 
            axes = [
                fig.add_subplot(1, 2, 1, projection=global_projection),
            ]

        # Global map
        make_global_plot(
            axes[0],
            global_center_lat,
            global_center_lon
        )

        # Local map 
        if observer is not None: 
            make_local_plot(
                axes[1],
                width_miles,
                height_miles
            )

        plt.tight_layout()

        return fig, axes





    observer = location_radio.value 
    fig, axes = make_observatory_figure(
        observer,
        global_center_lon=270,
        global_center_lat=0,
        width_miles=1000,
        height_miles=1000
    )


    return (fig,)


@app.cell
def _(add_tabs, fig, location_radio, mo):
    mo.vstack(
        [
            mo.hstack(
                [ 
                    location_radio, 
                    fig, 
                ], 
                widths=[0.3, 0.65],  # relative widths 
                align="start",
            ), 
            mo.accordion(
                {"Add a location": add_tabs},
                expanded=False,
            )
        ]
    )

    return


@app.cell
def _():
    # To do: decide what to do if points are not on this side of the earth 

    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
