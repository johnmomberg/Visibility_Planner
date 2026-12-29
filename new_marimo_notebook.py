# /// script
# requires-python = ">=3.15"
# dependencies = [
#     "marimo>=0.23.11",
# ]
# ///

import marimo

__generated_with = "0.25.2"
app = marimo.App()


@app.cell(hide_code=True)
def _():
    # Imports 
    import src 

    import marimo as mo 

    import matplotlib.pyplot as plt 
    import numpy as np 

    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    import astropy 
    import astropy.units as u 
    import skyplothelper as sph
    import astroquery.vizier 


    return astropy, astroquery, ccrs, cfeature, mo, np, plt, src, u


@app.cell(hide_code=True)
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


@app.cell(hide_code=True)
def _(get_observers, mo):
    # 2: Create observer radio 

    def format_observer_label(observer):
        return f"{observer.name} ({observer.coord_str})"

    observer_options = {format_observer_label(obs): obs for obs in get_observers()}

    observer_radio = mo.ui.radio(
        options=observer_options,
    )
    return (observer_radio,)


@app.cell(hide_code=True)
def _(get_observers, mo):
    # 3: Create UI elements for Observer selection 

    # Reference get_observers() so the accordion collapses again after submission
    _ = get_observers()



    observatory_name_form = (
        mo.md("{observatory_name}")
        .batch(
            observatory_name=mo.ui.text(
                label="Observatory name:",
                placeholder="e.g. 'VLA'",
            )
        )
        .form(submit_button_label="Add location", clear_on_submit=True)
    )





    lat_input = mo.ui.number(
        start=-90.0, stop=90.0, step=0.1, value=0.0, full_width=True
    )
    lat_row = mo.hstack(
        [mo.md("**Latitude:**"), lat_input, mo.md("(-90° to +90°)")],
        widths=[4, 2, 4],
        align="center",
    )

    lon_input = mo.ui.number(
        start=-180.0, stop=180.0, step=0.1, value=0.0, full_width=True
    )
    lon_row = mo.hstack(
        [mo.md("**Longitude:**"), lon_input, mo.md("(-180° to +180°)")],
        widths=[4, 2, 4],
        align="center",
    )

    alias_input = mo.ui.text(
        placeholder="e.g. 'Custom Location'", full_width=True
    )
    alias_row = mo.hstack(
        [mo.md("**Alias (optional):**"), alias_input, mo.md("")],
        widths=[4, 6, 0.2],
        align="center",
    )

    submit_button = mo.ui.run_button(label="Add location")
    submit_row = mo.hstack([mo.md(""), submit_button], widths=[7, 3])

    lat_lon_form = mo.vstack([lat_row, lon_row, alias_row, submit_row])


    observer_lookup_name_str = "Look up observatory name" 
    observer_enter_latlong_str = "Enter lat / long coords"
    observer_tabs = mo.ui.tabs(
        {
            observer_lookup_name_str: observatory_name_form,
            observer_enter_latlong_str: lat_lon_form,
        },
        value=observer_lookup_name_str, 
        orientation="horizontal",
    )




    return (
        alias_input,
        lat_input,
        lon_input,
        observatory_name_form,
        observer_enter_latlong_str,
        observer_lookup_name_str,
        observer_tabs,
        submit_button,
    )


@app.cell(hide_code=True)
def _(
    alias_input,
    lat_input,
    lon_input,
    observatory_name_form,
    observer_enter_latlong_str,
    observer_lookup_name_str,
    observer_tabs,
    set_observers,
    src,
    submit_button,
):
    # 4: Create more UI elements for Observer selection 

    if observer_tabs.value == observer_lookup_name_str and observatory_name_form.value is not None:
        observatory_name = observatory_name_form.value["observatory_name"].strip()
        if observatory_name:
            new_obs = src.get_observer(observatory_name=observatory_name)
            set_observers(lambda current: current + [new_obs])

    elif observer_tabs.value == observer_enter_latlong_str and submit_button.value:
        lat = lat_input.value
        lon = lon_input.value
        observatory_alias = alias_input.value.strip() or None
        if lat is not None and lon is not None:
            new_obs = src.get_observer(lat_long_tuple=(lat, lon), alias=observatory_alias)
            set_observers(lambda current: current + [new_obs])


    return


@app.cell(hide_code=True)
def _(ccrs, cfeature, get_observers, mo, np, plt, selected_obs):
    # 5: Create map of Earth showing observer locations 



    def add_cartopy_features(ax, include_states=False): 

        ax.stock_img()

        ax.add_feature(
            cfeature.COASTLINE, 
            edgecolor="black", 
            linewidth=1.2, 
            zorder=3, 
        )

        ax.add_feature(cfeature.LAKES)

        # # Rivers
        # ax.add_feature(
        #     cfeature.RIVERS,
        #     edgecolor="#DCEAF2",
        #     linewidth=0.5,
        #     zorder=2
        # )

        # Country borders 
        ax.add_feature(
            cfeature.BORDERS,
            edgecolor="black", 
            linewidth=1.2,
            zorder=3
        )

        # State borders 
        if include_states: 
            ax.add_feature(
                cfeature.STATES,
                edgecolor="gray",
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
            color="black",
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
                color="black",
                linewidth=1.5,
                transform=ccrs.PlateCarree(),
                zorder=5
            )





    def add_observer_marker(ax, observer, **kwargs):

        if observer is None: 
            return 

        lat = observer.location.lat.deg
        lon = observer.location.lon.deg

        ax.scatter(
            lon,
            lat,
            transform=ccrs.PlateCarree(),
            **kwargs 
        )




    def mark_all_observers(ax, selected_obs): 

        # Mark unselected 
        all_observers = get_observers()
        for unselected_observer in all_observers:
            add_observer_marker(
                ax, 
                unselected_observer,
                color="blue", 
                s=50, 
                zorder=9, 
                edgecolor="black", 
            ) 

        # Mark selected 
        add_observer_marker(
            ax, 
            selected_obs, 
            color="red", 
            s=100, 
            zorder=10, 
            edgecolor="black", 
        )




    global_figsize = (10, 5)
    local_figsize = (10, 5)



    def plot_observer_global(selected_obs, local_ax=None): 

        # Create figure 
        fig = plt.figure(
            figsize=global_figsize,
            facecolor="none"
        )

        # Global map 
        global_projection = ccrs.Mollweide()
        global_ax = fig.add_subplot(
            projection=global_projection
        )
        add_cartopy_features(global_ax) 
        mark_all_observers(global_ax, selected_obs)


        # Draw boundary of local map on global map
        if local_ax is None:
            return fig, global_ax 
        if hasattr(local_ax, "projection"):  
            xmin, xmax = local_ax.get_xlim()
            ymin, ymax = local_ax.get_ylim()
            x = np.linspace(xmin, xmax, 100)
            y = np.linspace(ymin, ymax, 100)
            border_x = np.concatenate([
                x,
                np.full_like(y, xmax),
                x[::-1],
                np.full_like(y, xmin)
            ])
            border_y = np.concatenate([
                np.full_like(x, ymin),
                y,
                np.full_like(x, ymax),
                y[::-1]
            ])
            global_ax.plot(
                border_x,
                border_y,
                transform=local_ax.projection,
                color="red",
                linewidth=1.5,
                zorder=10
            )

        fig.tight_layout() 

        return fig, global_ax 




    def plot_observer_local(selected_obs): 

        # Create figure 
        fig = plt.figure(
            figsize=local_figsize,
            facecolor="none"
        ) 

        if selected_obs is None: 
            local_ax = fig.add_subplot() 
            return fig, local_ax 

        # Make local projection 
        local_center_lat = selected_obs.location.lat.deg
        local_center_lon = selected_obs.location.lon.deg
        local_projection = ccrs.AzimuthalEquidistant(
            central_latitude=local_center_lat,
            central_longitude=local_center_lon
        )

        # Make local axis 
        local_ax = fig.add_subplot(
            projection=local_projection
        ) 
        width_miles = 2000 
        height_miles = 1000  
        meters_per_mile = 1609.344
        width = width_miles * meters_per_mile 
        height = height_miles * meters_per_mile 
        local_ax.set_xlim(-width / 2, width / 2)
        local_ax.set_ylim(-height / 2, height / 2)
        add_cartopy_features(local_ax, include_states=True)
        mark_all_observers(local_ax, selected_obs)

        # Set border of local ax to be the same color as the highlight on global ax 
        for spine in local_ax.spines.values():
            spine.set_color("red")
            spine.set_linewidth(1.5)

        # Add information box
        local_ax.annotate(
            f"{selected_obs.name}\n"
            f"Lat: {selected_obs.location.lat.deg:.2f}, \nLong: {selected_obs.location.lon.deg:.2f}",
            xy=(local_center_lon, local_center_lat),
            xycoords=ccrs.PlateCarree()._as_mpl_transform(local_ax),
            xytext=(0, 30),
            textcoords='offset points',
            ha='center',
            va='bottom',
            color='black',
            fontsize=14,
            bbox=dict(
                boxstyle='round,pad=0.4',
                facecolor='white',
                edgecolor='black',
                alpha=0.9,
            ),
            arrowprops=dict(
                arrowstyle='->',
                color='black',
                linewidth=1.5,
            ),
        )

        fig.tight_layout() 

        return fig, local_ax 






    # Create the observer maps (only re-runs when selected_obs changes)
    observer_local_fig, observer_local_ax = plot_observer_local(selected_obs)
    observer_global_fig, observer_global_ax = plot_observer_global(selected_obs, observer_local_ax)
    observer_right_side = mo.vstack([observer_global_fig, observer_local_fig], align="center")


    return global_figsize, local_figsize, observer_right_side


@app.cell(hide_code=True)
def _(mo, src):
    # 6: Set up initial list of targets 

    initial_targets = [
        # src.get_target(simbad_name="Achernar"), 
        src.get_target(JPL_horizons_name="499", alias="Mars"), 
        src.get_target(radec_str="01 37 42.84548 -57 14 12.3101", alias="Test Point 1"), 
        src.get_target(radec_tuple_deg=(93.4, 30.5), alias="Test Point 2")
    ]

    get_targets, set_targets = mo.state(initial_targets)
    return get_targets, set_targets


@app.cell(hide_code=True)
def _(get_targets, mo):
    # 7: Create target radio 

    def format_target_label(target): 
        if target["DEC_rate"][0] == 0: 
            return f"{target["targetname"][0]} ({target["RA"][0]:.2f}° RA, {target["DEC"][0]:.2f}° dec)"
        else: 
            return f"{target["targetname"][0]} (moving target)"

    target_options = {format_target_label(target): target for target in get_targets()}

    target_radio = mo.ui.radio(
        options=target_options,
    )
    return (target_radio,)


@app.cell(hide_code=True)
def _(get_targets, mo):
    # 8: Create UI elements for Target selection 

    # Reference get_observers() so the accordion collapses again after submission
    _ = get_targets()




    simbad_name_form = (
        mo.md("{simbad_name}")
        .batch(
            simbad_name=mo.ui.text(
                label="Simbad name:",
                placeholder="e.g. 'Achernar'",
            )
        )
        .form(submit_button_label="Add target", clear_on_submit=True)
    )




    JPL_horizons_name_form = (
        mo.md("{JPL_horizons_name}")
        .batch(
            JPL_horizons_name=mo.ui.text(
                label="JPL Horizons name:",
                placeholder="e.g. '499'",
            )
        )
        .form(submit_button_label="Add target", clear_on_submit=True)
    )





    ra_input = mo.ui.number(
        start=0.0, stop=360.0, step=0.1, value=0.0, full_width=True
    )
    ra_row = mo.hstack(
        [mo.md("**Right Ascension:**"), ra_input, mo.md("(0° to 360°)")],
        widths=[5, 2, 4],
        align="center",
    )

    dec_input = mo.ui.number(
        start=-180.0, stop=180.0, step=0.1, value=0.0, full_width=True
    )
    dec_row = mo.hstack(
        [mo.md("**Declination:**"), dec_input, mo.md("(-90° to +90°)")],
        widths=[4, 2, 4],
        align="center",
    )

    target_alias_input = mo.ui.text(
        placeholder="e.g. 'Custom Target'", full_width=True
    )
    target_alias_row = mo.hstack(
        [mo.md("**Alias (optional):**"), target_alias_input, mo.md("")],
        widths=[4, 6, 0.2],
        align="center",
    )

    target_submit_button = mo.ui.run_button(label="Add target")
    target_submit_row = mo.hstack([mo.md(""), target_submit_button], widths=[7, 3])

    ra_dec_form = mo.vstack([ra_row, dec_row, target_alias_row, target_submit_row])





    target_lookup_simbad_str = "SIMBAD" 
    target_lookup_jpl_horizons_str = "JPL Horizons" 
    target_enter_radec = "RA / dec coords"
    target_tabs = mo.ui.tabs(
        {
            target_lookup_simbad_str: simbad_name_form, 
            target_lookup_jpl_horizons_str: JPL_horizons_name_form, 
            target_enter_radec: ra_dec_form,
        },
        value=target_lookup_simbad_str, 
        orientation="horizontal",
    )


    return (
        JPL_horizons_name_form,
        dec_input,
        ra_input,
        simbad_name_form,
        target_alias_input,
        target_enter_radec,
        target_lookup_jpl_horizons_str,
        target_lookup_simbad_str,
        target_submit_button,
        target_tabs,
    )


@app.cell(hide_code=True)
def _(
    JPL_horizons_name_form,
    dec_input,
    ra_input,
    set_targets,
    simbad_name_form,
    src,
    target_alias_input,
    target_enter_radec,
    target_lookup_jpl_horizons_str,
    target_lookup_simbad_str,
    target_submit_button,
    target_tabs,
):
    # 9: Create more UI elements for Target selection 

    if target_tabs.value == target_lookup_simbad_str and simbad_name_form.value is not None:
        target_name = simbad_name_form.value["simbad_name"].strip()
        if target_name:
            new_target = src.get_target(simbad_name=target_name)
            set_targets(lambda current: current + [new_target])

    elif target_tabs.value == target_lookup_jpl_horizons_str and JPL_horizons_name_form.value is not None: 
        target_name = JPL_horizons_name_form.value["JPL_horizons_name"].strip()
        if target_name:
            new_target = src.get_target(JPL_horizons_name=target_name)
            set_targets(lambda current: current + [new_target])

    elif target_tabs.value == target_enter_radec and target_submit_button.value:
        ra = ra_input.value
        dec = dec_input.value
        target_alias = target_alias_input.value.strip() or None
        if ra is not None and dec is not None:
            new_target = src.get_target(radec_tuple_deg=(ra, dec), alias=target_alias)
            set_targets(lambda current: current + [new_target])


    return


@app.cell(hide_code=True)
def _(astropy, astroquery, u):
    # 10: Find the brightest stars 

    vizier = astroquery.vizier.Vizier(
        columns=["HR", "Name", "RAJ2000", "DEJ2000", "Vmag"],
        row_limit=-1,
        vizier_server="vizier.cfa.harvard.edu"
    )
    catalog = vizier.get_catalogs("V/50/catalog")[0]
    catalog.sort("Vmag")

    mask = (
        ~catalog["RAJ2000"].mask &
        ~catalog["DEJ2000"].mask &
        ~catalog["Vmag"].mask
    )
    catalog = catalog[mask]

    ra_deg = astropy.coordinates.Angle(catalog["RAJ2000"], unit=u.hourangle).degree
    dec_deg = astropy.coordinates.Angle(catalog["DEJ2000"], unit=u.deg).degree
    catalog["RA_deg"] = ra_deg
    catalog["Dec_deg"] = dec_deg 


    return (catalog,)


@app.cell(hide_code=True)
def _(
    astropy,
    catalog,
    ccrs,
    global_figsize,
    i_local_slider,
    local_figsize,
    mo,
    np,
    plt,
    range_sl,
    selected_obs,
    selected_target,
    target_min_altitude,
    x_dates_1d,
):
    # 11: Create target plot 



    def add_gridlines(ax, deg_spacing=15): 

        # Latitude/longitude lines
        ax.gridlines(
            crs=ccrs.PlateCarree(),
            color="#3f3f3f",
            linewidth=0.8,
            xlocs=np.arange(-180, 179.999, deg_spacing),
            ylocs=np.arange(-90, 89.999, deg_spacing),
            zorder=2
        )




    def setup_star_plot(ax, selected_obs=None, max_mag=10): 

        ax.set_facecolor("black")

        ra_range = np.linspace(0, 360, 1000)
        ax.plot(ra_range, np.zeros_like(ra_range), color="white", lw=0.6, transform=ccrs.PlateCarree())


        ##### 
        # # Old version 
        # Add stars to plot 
        # min_size = 0.1
        # max_size = 10 
        # stars_to_plot = catalog[catalog["Vmag"] <= max_mag]
        # sizes = np.interp(
        #     stars_to_plot["Vmag"],
        #     (stars_to_plot["Vmag"].min(), stars_to_plot["Vmag"].max()),
        #     (max_size, min_size)
        # )
        # ax.scatter(stars_to_plot["RA_deg"], stars_to_plot["Dec_deg"], s=sizes, transform=ccrs.PlateCarree(), color="white")
        #####


        #####
        # New version 
        stars_to_plot = catalog[catalog["Vmag"] <= max_mag]

        # (minimum, maximum, color, marker size)
        plot_ranges = [
            (None, 0, '#ffffff', 32),
            (0, 2, '#c4c4c4', 16),
            (2, 4, '#a1a1a1', 8),
            (4, 6, '#777777', 4),
            (6, 8, '#555555', 2),
            (8, None, '#333333', 1),
        ]

        for lower, upper, color, size in plot_ranges:

            # Identify values within this range
            if lower is None:
                mask3 = stars_to_plot["Vmag"] < upper
            elif upper is None:
                mask3 = stars_to_plot["Vmag"] >= lower
            else:
                mask3 = (stars_to_plot["Vmag"] >= lower) & (stars_to_plot["Vmag"] < upper)

            # Plot points
            ax.scatter(
                stars_to_plot["RA_deg"][mask3], stars_to_plot["Dec_deg"][mask3],
                color=color,
                s=size,
                transform=ccrs.PlateCarree() 
            )
        #####


        # Show minimum/maximum declination available to the selected observer 
        if selected_obs is not None: 
            latitude = selected_obs.location.lat.deg
            min_altitude = target_min_altitude.value 
            dec_min = latitude + min_altitude - 90
            dec_max = latitude + 90 - min_altitude
            dec_min = max(-90, dec_min)
            dec_max = min(90, dec_max) 
            ax.plot(ra_range, dec_min*np.ones_like(ra_range), color="orange", transform=ccrs.PlateCarree())
            ax.plot(ra_range, dec_max*np.ones_like(ra_range), color="orange", transform=ccrs.PlateCarree(), label="Min/max observable \ndeclination")

            ax.legend()




    def plot_target_global(selected_target, selected_obs, local_ax=None): 

        # Create figure 
        fig = plt.figure(
            figsize=global_figsize,
            facecolor="none"
        )

        # Global projection
        global_projection = ccrs.Mollweide()
        global_ax = fig.add_subplot(
            projection=global_projection
        )
        global_ax.set_global()

        setup_star_plot(global_ax, selected_obs=selected_obs, max_mag=4)
        add_gridlines(global_ax, deg_spacing=15) 

        # Add dots showing path of selected_target 

        if selected_target is not None: 

            global_ax.scatter(
                selected_target["RA"], selected_target["DEC"], 
                color="#062c00", 
                s=2, 
                transform=ccrs.PlateCarree(), 
            )

            if selected_obs is not None: 
                # Reference values from visibility plot slider 
                date_start = x_dates_1d[range_sl.value[0]]
                date_end = x_dates_1d[range_sl.value[1]]

                # Convert start/end dates to Julian Dates
                jd_start = astropy.time.Time(date_start.to_pydatetime()).jd
                jd_end = astropy.time.Time(date_end.to_pydatetime()).jd

                # Crop Astropy table
                selected_target_cropped = selected_target[
                    (selected_target['datetime_jd'] >= jd_start) &
                    (selected_target['datetime_jd'] <= jd_end)
                ]
            else: 
                selected_target_cropped = selected_target 

            global_ax.scatter(
                selected_target_cropped["RA"], selected_target_cropped["DEC"], 
                color="lime", 
                s=2, 
                transform=ccrs.PlateCarree(), 
            )

        # Draw boundary of local map on global map
        if local_ax is None:
            return fig, global_ax 
        if hasattr(local_ax, "projection"): 
            xmin, xmax = local_ax.get_xlim()
            ymin, ymax = local_ax.get_ylim()
            x = np.linspace(xmin, xmax, 100)
            y = np.linspace(ymin, ymax, 100)
            border_x = np.concatenate([
                x,
                np.full_like(y, xmax),
                x[::-1],
                np.full_like(y, xmin)
            ])
            border_y = np.concatenate([
                np.full_like(x, ymin),
                y,
                np.full_like(x, ymax),
                y[::-1]
            ])
            global_ax.plot(
                border_x,
                border_y,
                transform=local_ax.projection,
                color="deepskyblue",
                linewidth=1.5,
                zorder=10
            )

        return fig, global_ax  





    def plot_target_local(selected_target, selected_obs=None, i_local=0): 

        # Create figure 
        fig = plt.figure(
            figsize=local_figsize,
            facecolor="none"
        ) 

        if selected_target is None: 
            local_ax = fig.add_subplot() 
            return fig, local_ax 

         # Make local projection 
        local_center_lat = selected_target["DEC"][i_local]
        local_center_lon = selected_target["RA"][i_local]
        local_projection = ccrs.AzimuthalEquidistant(
            central_latitude=local_center_lat,
            central_longitude=local_center_lon
        )

        # Make local axis 
        local_ax = fig.add_subplot(
            projection=local_projection
        )

        circum_earth = 40_075_017 # Circumference of the Earth, meters 
        width_degrees = 15  
        width_meters = width_degrees/360 * circum_earth 
        height_meters = width_meters/2 
        local_ax.set_xlim(-width_meters / 2, width_meters / 2)
        local_ax.set_ylim(-height_meters / 2, height_meters / 2)
    
        setup_star_plot(local_ax, selected_obs=selected_obs)
        add_gridlines(local_ax, deg_spacing=5) 

        # Set border of local ax to be the same color as the highlight on global ax 
        for spine in local_ax.spines.values():
            spine.set_color("deepskyblue")
            spine.set_linewidth(1.5)

        # Add dots showing path of selected_target 
        if selected_target is not None: 
            local_ax.scatter(
                selected_target["RA"], selected_target["DEC"], 
                color="lime", 
                s=10, 
                alpha=0.2, 
                transform=ccrs.PlateCarree(), 
            )

            # Highlight selected point 
            local_ax.scatter(
                local_center_lon, local_center_lat, 
                color='lime', 
                s=20, 
                transform=ccrs.PlateCarree(), 
            )  

        fig.tight_layout() 

        return fig, local_ax  




    # Create the target maps (only re-runs when selected_target changes)
    target_local_fig, target_local_ax = plot_target_local(selected_target=selected_target, selected_obs=selected_obs, i_local=i_local_slider.value)
    target_global_fig, target_global_ax = plot_target_global(selected_target=selected_target, selected_obs=selected_obs, local_ax=target_local_ax)
    target_right_side = mo.vstack([target_global_fig, target_local_fig], align="center")




    return (target_right_side,)


@app.cell(hide_code=True)
def _(selected_obs, selected_target, src):
    # 12: Calculate visibility 

    if selected_obs is not None and selected_target is not None: 
        visibility_1d = src.calc_visibility(selected_obs, selected_target)
        x_dates_1d, y_times_1d, target_alt_2d = src.reshape_altitude(visibility_1d["datetime_jd"], selected_obs, visibility_1d["target_alt"])
        _, _, sun_alt_2d, = src.reshape_altitude(visibility_1d["datetime_jd"], selected_obs, visibility_1d["sun_alt"])


    else:
        x_dates_1d, y_times_1d, target_alt_2d, sun_alt_2d = None, None, None, None

    return sun_alt_2d, target_alt_2d, x_dates_1d, y_times_1d


@app.cell(hide_code=True)
def _(
    angle_input,
    highlight_night,
    highlight_target_above_horizon,
    include_twilight_bg,
    plot_appearance,
    range_sl,
    selected_obs,
    selected_target,
    show_target_altitude,
    src,
    sun_alt_2d,
    target_alt_2d,
    target_min_altitude,
    x_dates_1d,
    y_times_1d,
):
    # 13: Create visibility plot 

    if selected_obs is not None and selected_target is not None:

        if plot_appearance.value == True: 
            d_or_c = "contour" 
        else: 
            d_or_c = "discrete" 

        fig_visibility, ax_visibility = src.plot_visibility(
            x_dates_1d, y_times_1d, target_alt_2d, sun_alt_2d,
            selected_obs, selected_target, 
            sun_max_alt=-angle_input.value, 
            target_min_alt=target_min_altitude.value, 
            include_twilight_bg=include_twilight_bg.value, 
            highlight_night = highlight_night.value, 
            highlight_target_above_horizon=highlight_target_above_horizon.value, 
            show_target_altitude = show_target_altitude.value, 
            discrete_or_contour = d_or_c, 
        )
        ax_visibility.set_xlim(x_dates_1d[range_sl.value[0]], x_dates_1d[range_sl.value[1]]) 
    else:
        fig_visibility = None



    return (fig_visibility,)


@app.cell(hide_code=True)
def _(mo, selected_obs, selected_target, x_dates_1d):
    # 14: Create x-axis range slider for visibility plot 

    if selected_obs is not None and selected_target is not None and x_dates_1d is not None:
        range_sl = mo.ui.range_slider(
            start=0,
            stop=len(x_dates_1d) - 1,
            step=1,
            value=[0, len(x_dates_1d) - 1],
            show_value=False,
            label="X-axis date range", 
            full_width=True, 
        )
    else:
        range_sl = mo.ui.range_slider(start=0, stop=0, value=[0, 0])
    return (range_sl,)


@app.cell(hide_code=True)
def _(mo, range_sl, selected_obs, selected_target, x_dates_1d):
    # 15: Create label below x-axis range slider 

    if selected_obs is not None and selected_target is not None and x_dates_1d is not None:
        range_sl_label = mo.md(
            f"Selected range: **{x_dates_1d[range_sl.value[0]].date()}** → **{x_dates_1d[range_sl.value[1]].date()}** ({range_sl.value[1] - range_sl.value[0]} days)"
        )
    else:
        range_sl_label = mo.md("")
    return (range_sl_label,)


@app.cell(hide_code=True)
def _(observer_radio):
    # 16: Select observer that was selected by observer_radio 
    selected_obs = observer_radio.value 

    return (selected_obs,)


@app.cell(hide_code=True)
def _(target_radio):
    # 17: Select target that was selected by target_radio 
    selected_target = target_radio.value 

    return (selected_target,)


@app.cell(hide_code=True)
def _(mo, observer_radio, observer_right_side, observer_tabs):
    # 18: Setup the choose_observer section   

    observer_title_text = mo.md("##Step 1 of 3: Choose Observer")
    add_location_dropdown = mo.accordion(
        {"Add a location": observer_tabs},
        expanded=False,
    )
    observer_left_side = mo.vstack([observer_title_text, observer_radio, add_location_dropdown])

    choose_observer = mo.hstack(
        [observer_left_side, observer_right_side],
        widths=[40, 60], 
        gap=4, 
        justify="space-between",  # pushes items to opposite ends
    )

    return (choose_observer,)


@app.cell(hide_code=True)
def _(
    i_local_slider,
    i_local_slider_label,
    mo,
    target_radio,
    target_right_side,
    target_tabs,
):
    # 19: Setup the choose_target section 

    target_title_text = mo.md("##Step 2 of 3: Choose Target")
    add_target_dropdown = mo.accordion(
        {"Add a target": target_tabs}, 
        expanded=False 
    ) 



    target_left_side = mo.vstack([target_title_text, target_radio, add_target_dropdown, i_local_slider, i_local_slider_label])

    choose_target = mo.hstack(
        [target_left_side, target_right_side],
        widths=[40, 60], 
        gap=4, 
        justify="space-between",  # pushes items to opposite ends
    )


    return (choose_target,)


@app.cell(hide_code=True)
def _(mo, selected_target):
    # 20: Create i_local_slider 

    if selected_target is not None:
        i_local_slider = mo.ui.slider(
            start=0,
            stop=len(selected_target["DEC"]) - 1,
            step=1,
            value=0,
            show_value=False, 
            full_width=True, 
        )
    else:
        i_local_slider = mo.ui.slider(start=0, stop=0, value=0, show_value=False)



    return (i_local_slider,)


@app.cell(hide_code=True)
def _(i_local_slider, mo, selected_target):
    # 21: Create date label for i_local_slider 

    if selected_target is not None: 
        i_local_slider_label = f"{selected_target["datetime_str"][i_local_slider.value]} \nRA: {selected_target["RA"][i_local_slider.value]:.2f}, Dec: {selected_target["DEC"][i_local_slider.value]:.2f}" 
    else:
        i_local_slider_label = mo.md("")



    return (i_local_slider_label,)


@app.cell
def _(mo):
    # 22: Create detailed plot controls 

    include_twilight_bg = mo.ui.checkbox(value=True, label="Bg twilight levels") 
    highlight_night = mo.ui.checkbox(value=True, label="Highlight night") 
    highlight_target_above_horizon = mo.ui.checkbox(value=True, label="Highlight target visible")
    show_target_altitude = mo.ui.checkbox(value=True, label="Display target altitude")
    plot_appearance = mo.ui.checkbox(value=True, label="Smooth values")

    # min_sun_angle_below_horizon = mo.ui.number(start=0.0, stop=18.0, step=6.0, value=12.0, label="Night: sun >")

    # min_sun_angle_below_horizon = (
    #     mo.md("Night: Sun at least {angle}° below horizon")
    #     .batch(
    #         angle=mo.ui.number(start=0.0, stop=18.0, step=6.0, value=12.0)
    #     )
    # )

    angle_input = mo.ui.number(start=0.0, stop=18.0, step=6.0, value=12.0, full_width=True)

    min_sun_angle_below_horizon = mo.hstack(
        ["sun", angle_input, mo.md("° below horizon")],
        widths=[1, 2, 4],
        align="center",
    )


    target_min_altitude = mo.ui.number(start=0.0, stop=45.0, step=5.0, value=25.0, label="Minimum target altitude:") 


    return (
        angle_input,
        highlight_night,
        highlight_target_above_horizon,
        include_twilight_bg,
        min_sun_angle_below_horizon,
        plot_appearance,
        show_target_altitude,
        target_min_altitude,
    )


@app.cell
def _(
    fig_visibility,
    highlight_night,
    highlight_target_above_horizon,
    include_twilight_bg,
    min_sun_angle_below_horizon,
    mo,
    plot_appearance,
    range_sl,
    range_sl_label,
    show_target_altitude,
    target_min_altitude,
):
    # 22: Create part 3 

    visibility_title_text = mo.md("##Step 3 of 3: View visibility")

    plot_options = mo.vstack([
        include_twilight_bg, 
        highlight_night, 
        highlight_target_above_horizon, 
        show_target_altitude, 
        plot_appearance, 
        mo.md(f"**Darkness threshold:**"), 
        min_sun_angle_below_horizon, 
        mo.md(f"**Target altitude threshold:**"), 
        target_min_altitude 
    ])

    fig_and_controls_left = mo.hstack(
        [plot_options, fig_visibility],
        widths=[1, 4],
        align="start",
    )

    visibility_controls = mo.vstack([visibility_title_text, fig_and_controls_left, range_sl, range_sl_label])


    return (visibility_controls,)


@app.cell(hide_code=True)
def _(choose_observer, choose_target, mo, visibility_controls):
    # MAIN 

    mo.vstack([choose_observer, choose_target, visibility_controls])



    return


@app.cell(hide_code=True)
def _():
    # Temp / testing 


    # sph.add_constellation_lines(ax, color="white")
    # sph.add_constellation_labels(ax, color="tab:orange")


    # # ax.scatter(
    # #     target["RA"],
    # #     target["DEC"],
    # #     transform=ax.get_transform("icrs")
    # # )

    # selected_target


    # mo.md(f"Selected range: **{x_dates_1d[i_min].date()}** → **{x_dates_1d[i_max].date()}** ({i_max-i_min} days)")

    return


@app.cell
def _():
    # To do 

    # BACK EVERYTHING UP!! 
    # Make sure i can immediately switch to my old laptop 

    # i local slider: 
    # add vertical line showing where it is on the visibility plot 

    # Target map: make it zoom in as far as the observer's field of view 
    # Add controls to set the field of view. Then allow you to zoom out by a factor of 1, 2, etc. adn adjust the rotation angle. 

    # Add cache to functions to that it loads faster when you switch back and forth between targets 

    # Explain what lime green vs dark green is in target map 
    # Make them consistent between the local and global plot 
    # Add plt.plot (line instead of scatter plot) 

    # The orange line should be something that blocks out the region that is inaccessible 
    # Right now, it's not clear if above or below the line is what gets blocked out 


    return


@app.cell
def _():
    # # # magnitudes = catalog["Vmag"] 

    # # # # magnitudes[:10]

    # # # test = np.round(magnitudes)
    # # # # test = test - np.min(test)

    # # # # test




    # # Example data
    # values = np.array(catalog["Vmag"]) 
    # x = np.random.rand(len(values))
    # y = np.random.rand(len(values))

    # # Define value bins
    # bins = np.array([-2, 0, 2, 4, 6, 8, 10, 12])
    # bin_indices = np.digitize(values, bins[1:], right=False)

    # # Define marker sizes and colors for each bin
    # sizes = np.array([
    #     10, # -2 to 0 
    #     9, # 0 to 2 
    #     8, # 2 to 4 
    #     7, # 4 to 6 
    #     6, # 6 to 8 
    #     5, # 8 to 10 
    #     4, # 10 to 12 
    # ])
    # colors = [
    #     'white', 'blue', 'red', 'green', 
    #     'yellow', 'orange', 'purple', 
    # ]


    # # fig = plt.figure()
    # # ax33 = fig.add_subplot() 


    # # Plot each point using its corresponding size and color
    # for i in range(10):
    #     mask2 = bin_indices == i

    #     ax33.scatter(
    #         x[mask2], y[mask2],
    #         s=sizes[i],
    #         color=colors[i],
    #     )

    # ax33.set_facecolor("black")

    # plt.show() 






    return


@app.cell
def _():
    # # (minimum, maximum, color, marker size)
    # plot_ranges = [
    #     (None, 0, '#ffffff', 32),
    #     (0, 2, '#c4c4c4', 16),
    #     (2, 4, '#a1a1a1', 8),
    #     (4, 6, '#777777', 4),
    #     (6, 8, '#555555', 2),
    #     (8, None, '#333333', 1),
    # ]


    # values = catalog["Vmag"]  
    # x = np.random.rand(len(values))
    # y = np.random.rand(len(values))

    # fig = plt.figure(figsize=(15, 10))
    # ax33 = fig.add_subplot() 


    # for lower, upper, color, size in plot_ranges:

    #     # Identify values within this range
    #     if lower is None:
    #         mask3 = values < upper
    #     elif upper is None:
    #         mask3 = values >= lower
    #     else:
    #         mask3 = (values >= lower) & (values < upper)

    #     # Plot points
    #     ax33.scatter(
    #         x[mask3], y[mask3],
    #         color=color,
    #         s=size,
    #     )

    # ax33.set_facecolor("black")


    # plt.xlim((0.4, 0.45))
    # plt.ylim((0.4, 0.45))

    # plt.show() 


    return


@app.cell
def _():
    # mag = catalog["Vmag"] 
    # mag_rel = np.max(mag) 
    # flux_rel = 1 

    # flux = 10**(-1/2.5 * (mag - mag_rel)) * flux_rel 

    # # test = np.sqrt(-np.log(1/flux)) 



    # # Set desired output range
    # new_min = 1
    # new_max = 100 

    # # Original range
    # old_min = np.min(flux)
    # old_max = np.max(flux)

    # # Rescale values
    # new_values = new_min + (
    #     (flux - old_min) / (old_max - old_min)
    # ) * (new_max - new_min)


    # x = np.random.rand(len(flux))
    # y = np.random.rand(len(flux))

    # plt.scatter(x, y, s=new_values)

    # # plt.xlim((0.4, 0.6))
    # # plt.ylim((0.4, 0.6))

    # plt.show() 
    return


if __name__ == "__main__":
    app.run()
