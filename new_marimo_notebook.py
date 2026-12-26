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
        return f"{observer.name}: {observer.coord_str}"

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



    lat_lon_form = (
        mo.md(
            """
            {lat} (-90° to +90°)
        
            {lon} (-180° to +180°)

            {observatory_alias}
            """
        )
        .batch(
            lat=mo.ui.number(
                start=-90.0,
                stop=90.0,
                step=0.1,
                label="Latitude:",
                value=0.0
            ),
            lon=mo.ui.number(
                start=-180.0,
                stop=180.0,
                step=0.1,
                label="Longitude:",
                value=0.0
            ),
            observatory_alias=mo.ui.text(
                label="Alias (optional):",
                placeholder="e.g. 'Custom Location'",
            ),
        )
        .form(submit_button_label="Add location", clear_on_submit=True)
    )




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
        lat_lon_form,
        observatory_name_form,
        observer_enter_latlong_str,
        observer_lookup_name_str,
        observer_tabs,
    )


@app.cell(hide_code=True)
def _(
    lat_lon_form,
    observatory_name_form,
    observer_enter_latlong_str,
    observer_lookup_name_str,
    observer_tabs,
    set_observers,
    src,
):
    # 4: Create more UI elements for Observer selection 

    if observer_tabs.value == observer_lookup_name_str and observatory_name_form.value is not None:
        observatory_name = observatory_name_form.value["observatory_name"].strip()
        if observatory_name:
            new_obs = src.get_observer(observatory_name=observatory_name)
            set_observers(lambda current: current + [new_obs])

    elif observer_tabs.value == observer_enter_latlong_str and lat_lon_form.value is not None:
        lat = lat_lon_form.value["lat"]
        lon = lat_lon_form.value["lon"]
        observatory_alias = lat_lon_form.value["observatory_alias"].strip() or None
        if lat is not None and lon is not None:
            new_obs = src.get_observer(lat_long_tuple=(lat, lon), alias=observatory_alias)
            set_observers(lambda current: current + [new_obs])



    return


@app.cell(hide_code=True)
def _(ccrs, cfeature, get_observers, np, observer_radio, plt):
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
                color="dodgerblue", 
                s=15, 
                zorder=9, 
                edgecolor="black", 
            ) 

        # Mark selected 
        add_observer_marker(
            ax, 
            selected_obs, 
            color="red", 
            s=30, 
            zorder=10, 
            edgecolor="black", 
        )




    global_figsize = (10, 5)
    local_figsize = (10, 5)



    def observer_map_global(selected_obs, local_ax=None): 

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




    def observer_map_local(selected_obs): 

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

        fig.tight_layout() 

        return fig, local_ax 







    # def make_observatory_figure(selected_obs=None):

    #     figure_width = 10 
    #     width_miles = 1000 
    #     height_miles = 500  

    #     # Determine whether we need one or two plots
    #     has_local = selected_obs is not None

    #     # Calculate the ideal height of each map
    #     global_height = figure_width / 2
    #     local_height = figure_width * height_miles / width_miles

    #     # Set figure dimensions
    #     if has_local:
    #         figure_height = global_height + local_height
    #         height_ratios = [global_height, local_height]
    #     else:
    #         figure_height = global_height
    #         height_ratios = [global_height]

    #     # Create figure 
    #     fig = plt.figure(
    #         figsize=(figure_width, figure_height),
    #         facecolor="none"
    #     )
    #     gs = fig.add_gridspec(
    #         len(height_ratios), 1,
    #         height_ratios=height_ratios,
    #         hspace=0
    #     )



    #     # Global map 
    #     global_projection = ccrs.Mollweide()
    #     global_ax = fig.add_subplot(
    #         gs[0,0], 
    #         projection=global_projection
    #     )
    #     add_cartopy_features(global_ax) 
    #     mark_all_observers(global_ax, selected_obs)



    #     # Local projection and map (if selected_obs provided)
    #     if has_local:

    #         # Make local projection 
    #         local_center_lat = selected_obs.location.lat.deg
    #         local_center_lon = selected_obs.location.lon.deg
    #         local_projection = ccrs.AzimuthalEquidistant(
    #             central_latitude=local_center_lat,
    #             central_longitude=local_center_lon
    #         )

    #         # Make local axis 
    #         local_ax = fig.add_subplot(
    #             gs[1, 0],
    #             projection=local_projection
    #         )
    #         width = width_miles * 1609.344
    #         height = height_miles * 1609.344
    #         local_ax.set_xlim(-width / 2, width / 2)
    #         local_ax.set_ylim(-height / 2, height / 2)
    #         add_cartopy_features(local_ax, include_states=True)
    #         mark_all_observers(local_ax, selected_obs)



    #         # Draw boundary of local map on global map
    #         xmin, xmax = local_ax.get_xlim()
    #         ymin, ymax = local_ax.get_ylim()
    #         x = np.linspace(xmin, xmax, 100)
    #         y = np.linspace(ymin, ymax, 100)
    #         border_x = np.concatenate([
    #             x,
    #             np.full_like(y, xmax),
    #             x[::-1],
    #             np.full_like(y, xmin)
    #         ])
    #         border_y = np.concatenate([
    #             np.full_like(x, ymin),
    #             y,
    #             np.full_like(x, ymax),
    #             y[::-1]
    #         ])
    #         global_ax.plot(
    #             border_x,
    #             border_y,
    #             transform=local_projection,
    #             color="red",
    #             linewidth=1.5,
    #             zorder=10
    #         )

    #         # Set border of local ax to be the same color as the highlight on global ax 
    #         for spine in local_ax.spines.values():
    #             spine.set_color("red")
    #             spine.set_linewidth(1.5)



    #         axes = [global_ax, local_ax]

    #     else: 
    #         axes = [global_ax] 

    #     return fig, axes





    # fig_observer, axes_observer = make_observatory_figure(selected_obs)




    selected_obs = observer_radio.value 



    return observer_map_global, observer_map_local, selected_obs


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
        return f"{target["targetname"][0]}, {target["RA"][0]}, {target["DEC"][0]}"

    target_options = {format_target_label(target): target for target in get_targets()}

    target_radio = mo.ui.radio(
        options=target_options,
        label="### Step 2 of 3: Choose target",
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




    ra_dec_form = (
        mo.md(
            """
            {ra} (0.0° to 360.0°)

            {dec} (-90.0° to +90.0°)

            {target_alias}
            """
        )
        .batch(
            ra=mo.ui.number(
                start=0.0,
                stop=360.0,
                step=0.1,
                label="Right ascension:",
            ),
            dec=mo.ui.number(
                start=-90.0,
                stop=90.0,
                step=0.1,
                label="Declination:",
            ),
            target_alias=mo.ui.text(
                label="Alias (optional):",
                placeholder="e.g. 'Custom Target'",
            ),
        )
        .form(submit_button_label="Add target", clear_on_submit=True)
    )





    target_lookup_simbad_str = "Look up target name on Simbad" 
    target_lookup_jpl_horizons_str = "Look up target name on JPL Horizons" 
    target_enter_radec = "Enter right ascension / declination coordinates"
    target_tabs = mo.ui.tabs(
        {
            target_lookup_simbad_str: simbad_name_form, 
            target_lookup_jpl_horizons_str: JPL_horizons_name_form, 
            target_enter_radec: ra_dec_form,
        },
        value=target_lookup_simbad_str, 
        orientation="vertical",
    )




    return (
        JPL_horizons_name_form,
        ra_dec_form,
        simbad_name_form,
        target_enter_radec,
        target_lookup_jpl_horizons_str,
        target_lookup_simbad_str,
        target_tabs,
    )


@app.cell(hide_code=True)
def _(
    JPL_horizons_name_form,
    ra_dec_form,
    set_targets,
    simbad_name_form,
    src,
    target_enter_radec,
    target_lookup_jpl_horizons_str,
    target_lookup_simbad_str,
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

    elif target_tabs.value == target_enter_radec and ra_dec_form.value is not None:
        ra = ra_dec_form.value["ra"]
        dec = ra_dec_form.value["dec"]
        target_alias = ra_dec_form.value["target_alias"].strip() or None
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
def _(catalog, ccrs, np, plt, selected_obs, target_radio):
    # 11: Create target plot 


    def setup_star_plot(ax, max_mag=10): 

        ax.set_facecolor("black")

        # Latitude/longitude lines
        ax.gridlines(
            crs=ccrs.PlateCarree(),
            color="#595959",
            linewidth=0.6,
            xlocs=range(-180, 151, 15),
            ylocs=range(-90, 91, 15),
            zorder=2
        )
        ra_range = np.linspace(0, 360, 1000)
        ax.plot(ra_range, np.zeros_like(ra_range), color="white", lw=0.6, transform=ccrs.PlateCarree())

        if selected_target is not None: 
            ax.scatter(selected_target["RA"], selected_target["DEC"], transform=ccrs.PlateCarree())



        # Add stars to plot 
        min_size = 0.1
        max_size = 10 
        stars_to_plot = catalog[catalog["Vmag"] <= max_mag]
        sizes = np.interp(
            stars_to_plot["Vmag"],
            (stars_to_plot["Vmag"].min(), stars_to_plot["Vmag"].max()),
            (max_size, min_size)
        )
        ax.scatter(stars_to_plot["RA_deg"], stars_to_plot["Dec_deg"], s=sizes, transform=ccrs.PlateCarree(), color="white")


        if selected_obs is not None: 
            latitude = selected_obs.location.lat.deg
            min_altitude = 0 
            dec_min = latitude + min_altitude - 90
            dec_max = latitude + 90 - min_altitude
            dec_min = max(-90, dec_min)
            dec_max = min(90, dec_max) 
            ax.plot(ra_range, dec_min*np.ones_like(ra_range), color="orange", transform=ccrs.PlateCarree())
            ax.plot(ra_range, dec_max*np.ones_like(ra_range), color="orange", transform=ccrs.PlateCarree())






    def make_target_figure(selected_target=None):

        figure_width = 10 
        width_miles = 1000 
        height_miles = 500 

        # Determine whether we need one or two plots
        has_local = selected_target is not None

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

        # Create figure 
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
        global_ax = fig.add_subplot(
            gs[0,0], 
            projection=global_projection
        )
        global_ax.set_global()
        setup_star_plot(global_ax, max_mag=4)



        # Local projection and map (if selected_target provided)
        if has_local:

            # Make local projection 
            local_center_lat = selected_target["DEC"][0]
            local_center_lon = selected_target["RA"][0]
            local_projection = ccrs.AzimuthalEquidistant(
                central_latitude=local_center_lat,
                central_longitude=local_center_lon
            )

            # Make local axis 
            local_ax = fig.add_subplot(
                gs[1, 0],
                projection=local_projection
            )
            width = width_miles * 1609.344
            height = height_miles * 1609.344
            local_ax.set_xlim(-width / 2, width / 2)
            local_ax.set_ylim(-height / 2, height / 2)
            setup_star_plot(local_ax)



            # Draw boundary of local map on global map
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
                transform=local_projection,
                color="red",
                linewidth=1.5,
                zorder=10
            )

            # Set border of local ax to be the same color as the highlight on global ax 
            for spine in local_ax.spines.values():
                spine.set_color("red")
                spine.set_linewidth(1.5)



            axes = [global_ax, local_ax]

        else: 
            axes = [global_ax] 

        return fig, axes





    selected_target = target_radio.value 
    fig_target, axes_target = make_target_figure(selected_target)



    return (selected_target,)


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
    range_sl,
    selected_obs,
    selected_target,
    src,
    sun_alt_2d,
    target_alt_2d,
    x_dates_1d,
    y_times_1d,
):
    # 13: Create visibility plot 

    if selected_obs is not None and selected_target is not None:
        fig_visibility, ax_visibility = src.plot_visibility(
            x_dates_1d, y_times_1d, target_alt_2d, sun_alt_2d,
            selected_obs, selected_target, target_min_alt=15
        )
        i_min, i_max = range_sl.value
        ax_visibility.set_xlim(x_dates_1d[i_min], x_dates_1d[i_max]) 
    else:
        fig_visibility = None
    
    return i_max, i_min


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
        )
    else:
        range_sl = mo.ui.range_slider(start=0, stop=1, value=[0, 1])

    return (range_sl,)


@app.cell(hide_code=True)
def _(i_max, i_min, mo, selected_obs, selected_target, x_dates_1d):
    # 15: Create label below x-axis range slider 

    if selected_obs is not None and selected_target is not None and x_dates_1d is not None:
        range_sl_label = mo.md(
            f"Selected range: **{x_dates_1d[i_min].date()}** → **{x_dates_1d[i_max].date()}** ({i_max - i_min} days)"
        )
    else:
        range_sl_label = mo.md("")


    return


@app.cell(hide_code=True)
def _():
    # # Main 


    # mo.vstack(
    #     [
    #         mo.hstack(
    #             [ 
    #                 observer_radio, 
    #                 fig_observer, 
    #             ], 
    #             widths=[0.3, 0.7],  # relative widths 
    #             align="start",
    #         ), 
    #         mo.accordion(
    #             {"Add a location": observer_tabs},
    #             expanded=False,
    #         ), 
    #         mo.hstack( 
    #             [ 
    #                 target_radio, 
    #                 fig_target, 
    #             ], 
    #             widths=[0.3, 0.7], 
    #             align="start"
    #         ), 
    #         mo.accordion(
    #             {"Add a target": target_tabs}, 
    #             expanded=False 
    #         ), 
    #         fig_visibility, 
    #         range_sl, 
    #         range_sl_label 
    #     ]
    # )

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


@app.cell(hide_code=True)
def _(
    mo,
    observer_map_global,
    observer_map_local,
    observer_radio,
    observer_tabs,
    selected_obs,
):
    # Test new version of main (do not delete) 


    title_text =mo.md("##Step 1 of 3: Choose Observer")
    add_location_dropdown = mo.accordion(
        {"Add a location": observer_tabs},
        expanded=False,
    )
    left_side = mo.vstack([title_text, observer_radio, add_location_dropdown])

    fig_local, ax_local = observer_map_local(selected_obs) 
    fig_global, ax_global = observer_map_global(selected_obs, ax_local) 
    right_side = mo.vstack([fig_global, fig_local], align="center")

    choose_observer = mo.hstack(
        [left_side, right_side],
        widths=[40, 60], 
        gap=4, 
        justify="space-between",  # pushes items to opposite ends
    )

    choose_observer 


    return


@app.cell
def _(mo):
    test = mo.ui.number(
        start=-180.0,
        stop=180.0,
        step=0.1,
        label="Longitude:",
        value=0.0, 
        full_width=True, 
    ) 


    mo.hstack([test, mo.md("")], widths=[3,7]) 



    return


@app.cell
def _():
    # # From Marimo.io AI, needs to be tested 

    # observatory_name_form = (
    #     mo.md("{observatory_name}")
    #     .batch(
    #         observatory_name=mo.ui.text(
    #             label="Observatory name:",
    #             placeholder="e.g. 'VLA'",
    #         )
    #     )
    #     .form(submit_button_label="Add location", clear_on_submit=True)
    # )

    # lat_lon_form = (
    #     mo.md(
    #         """
    #         {lat}

    #         {lon}

    #         {observatory_alias}
    #         """
    #     )
    #     .batch(
    #         lat=mo.ui.number(
    #             start=-90.0,
    #             stop=90.0,
    #             step=0.1,
    #             label="Latitude (-90° to +90°):",
    #             value=0.0,
    #             full_width=True,
    #         ),
    #         lon=mo.ui.number(
    #             start=-180.0,
    #             stop=180.0,
    #             step=0.1,
    #             label="Longitude (-180° to +180°):",
    #             value=0.0,
    #             full_width=True,
    #         ),
    #         observatory_alias=mo.ui.text(
    #             label="Alias (optional):",
    #             placeholder="e.g. 'Custom Location'",
    #         ),
    #     )
    #     .form(submit_button_label="Add location", clear_on_submit=True)
    # )

    # # Wrap the form in an hstack to constrain its width
    # lat_lon_form_constrained = mo.hstack(
    #     [lat_lon_form, mo.md("")],
    #     widths=[3, 7],
    # )

    # observer_lookup_name_str = "Look up observatory name"
    # observer_enter_latlong_str = "Enter lat / long coords"
    # observer_tabs = mo.ui.tabs(
    #     {
    #         observer_lookup_name_str: observatory_name_form,
    #         observer_enter_latlong_str: lat_lon_form_constrained,
    #     },
    #     value=observer_lookup_name_str,
    #     orientation="horizontal",
    # )
    return


if __name__ == "__main__":
    app.run()
