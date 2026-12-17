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

    from astropy.wcs import WCS
    import skyplothelper as sph


    return WCS, ccrs, cfeature, mo, np, plt, sph, src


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
        label="### 1/3) Choose observer location",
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
            {lat} (-90.0° to +90.0°, south is negative)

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

    tabs_option1_str = "Look up observatory name" 
    tabs_option2_str = "Enter latitude / longitude coordinates"
    add_tabs = mo.ui.tabs(
        {
            tabs_option1_str: name_form,
            tabs_option2_str: lat_lon_form,
        },
        value=tabs_option1_str, 
        orientation="vertical",
    )
    return (
        add_tabs,
        lat_lon_form,
        name_form,
        tabs_option1_str,
        tabs_option2_str,
    )


@app.cell
def _(
    add_tabs,
    lat_lon_form,
    name_form,
    set_observers,
    src,
    tabs_option1_str,
    tabs_option2_str,
):
    # 4: Create UI elements 

    if add_tabs.value == tabs_option1_str and name_form.value is not None:
        name = name_form.value["name"].strip()
        if name:
            new_obs = src.get_observer(observatory_name=name)
            set_observers(lambda current: current + [new_obs])

    elif add_tabs.value == tabs_option2_str and lat_lon_form.value is not None:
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



        ax.stock_img()
        ax.coastlines()

        # # Ocean 
        # ax.add_feature(
        #     cfeature.OCEAN,
        #     facecolor="#DCEAF2",
        #     zorder=0
        # )

        # Lakes 
        ax.add_feature(
            cfeature.LAKES,
            # facecolor="#DCEAF2",
            # zorder=2
        )

        # # Rivers
        # ax.add_feature(
        #     cfeature.RIVERS,
        #     edgecolor="#DCEAF2",
        #     linewidth=0.5,
        #     zorder=2
        # )

        # # Land 
        # ax.add_feature(
        #     cfeature.LAND,
        #     facecolor="#F1EEE5",
        #     edgecolor="#A6A39A",
        #     linewidth=0.4,
        #     zorder=1
        # )

        # # Coastline 
        # ax.add_feature(
        #     cfeature.COASTLINE,
        #     edgecolor="#536575",
        #     linewidth=1.2,
        #     zorder=3
        # )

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






    def make_global_plot(ax, observer=None):

        add_cartopy_features(ax)

        add_observer_marker(ax, observer)

        all_observers = get_observers()
        for unselected_observer in all_observers:
            add_observer_marker(
                ax, unselected_observer,
                color="dodgerblue", size=15, zorder=9
            )


    def make_local_plot(
        ax, observer,
        width_miles=1000,
        height_miles=1000
    ):

        width = width_miles * 1609.344
        height = height_miles * 1609.344

        ax.set_xlim(-width / 2, width / 2)
        ax.set_ylim(-height / 2, height / 2)

        add_cartopy_features(ax, include_states=True)

        add_observer_marker(ax, observer)

        all_observers = get_observers()
        for unselected_observer in all_observers:
            add_observer_marker(
                ax, unselected_observer,
                color="dodgerblue", size=15, zorder=9
            )


    def make_observatory_figure(
        observer=None,
        width_miles=1000,
        height_miles=1000,
        figure_width=10
    ):

        # Determine whether we need one or two plots
        has_local = observer is not None

        # Calculate the ideal height of each map
        global_height = figure_width / 2

        local_height = figure_width * height_miles / width_miles

        # Set figure dimensions
        if has_local:
            figure_height = global_height + local_height
            height_ratios = [global_height, local_height]
        else:
            figure_height = global_height
            height_ratios = [global_height]

        fig = plt.figure(
            figsize=(figure_width, figure_height),
            facecolor="none"
        )

        gs = fig.add_gridspec(
            len(height_ratios), 1,
            height_ratios=height_ratios,
            hspace=0
        )

        # Global projection
        global_projection = ccrs.Mollweide()

        axes = [
            fig.add_subplot(gs[0, 0], projection=global_projection)
        ]

        # Global map
        make_global_plot(axes[0], observer)

        # Local projection and map (if observer provided)
        if has_local:

            local_center_lat = observer.location.lat.deg
            local_center_lon = observer.location.lon.deg

            local_projection = ccrs.AzimuthalEquidistant(
                central_latitude=local_center_lat,
                central_longitude=local_center_lon
            )

            local_ax = fig.add_subplot(
                gs[1, 0],
                projection=local_projection
            )

            make_local_plot(
                local_ax,
                observer,
                width_miles,
                height_miles
            )

            axes.append(local_ax)

        return fig, axes



    observer = location_radio.value 
    fig, axes = make_observatory_figure(
        observer,
        width_miles=1000,
        height_miles=500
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
                widths=[0.3, 0.7],  # relative widths 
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
def _(src):
    # target = src.get_target(target_name="499")
    target = src.get_target(target_name="Achernar")
    return (target,)


@app.cell
def _():
    # slider = mo.ui.slider(
    #     start=0,
    #     stop=100,
    #     step=1,
    #     value=0,
    #     label="Select a value",
    # )
    # slider
    return


@app.cell(hide_code=True)
def _(WCS):
    # Define celestial coordinate system once
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---AIT", "DEC--AIT"]
    w.wcs.crval = [180, 0]
    w.wcs.crpix = [180, 90]
    w.wcs.cdelt = [-1, 1]
    w.wcs.cunit = ["deg", "deg"]
    return (w,)


@app.cell(hide_code=True)
def _():
    # # Create figure and draw constant background + reactive point
    # fig2 = plt.figure(
    #     figsize=(12, 7), 
    #     facecolor="none"
    # )
    # ax = fig2.add_subplot(111, projection=w)
    # ax.set_facecolor('black')

    # ax.coords.grid(
    #     color="#7a7a7a",
    # )

    # # sph.add_constellation_boundaries(ax)
    # sph.add_constellation_lines(ax, color="white")
    # sph.add_constellation_labels(ax, color="white")

    # ax.plot(
    #     target.ra,
    #     target.dec,
    #     transform=ax.get_transform("icrs"),
    # )

    # ax.scatter(target.ra, target.dec, transform=ax.get_transform("icrs"))

    # fig2
    return


@app.cell(hide_code=True)
def _():
    # fig3 = plt.figure(figsize=(8,4))
    # plt.xlim((0,slider.value))
    # plt.show() 
    return


@app.cell
def _(plt, sph, target, w):
    from astropy.visualization.wcsaxes.frame import EllipticalFrame

    fig2 = plt.figure(
        figsize=(12, 7),
        facecolor="none"
    )

    ax = fig2.add_subplot(
        111,
        projection=w,
        frame_class=EllipticalFrame
    )

    ax.set_facecolor("none")

    # Draw a black background clipped to the elliptical projection
    from matplotlib.patches import Ellipse

    background = Ellipse(
        (0.5, 0.5), 1, 1,
        transform=ax.transAxes,
        facecolor="black",
        edgecolor="none",
        zorder=-100
    )

    ax.add_patch(background)

    ax.coords.grid(color="#7a7a7a")

    sph.add_constellation_lines(ax, color="white")
    sph.add_constellation_labels(ax, color="tab:orange")





    ax.scatter(
        target.ra,
        target.dec,
        transform=ax.get_transform("icrs")
    )

    fig2
    return


if __name__ == "__main__":
    app.run()
