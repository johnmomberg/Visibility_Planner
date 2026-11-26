import numpy as np 
import datetime as dt 
import pandas as pd 
from tqdm import tqdm 
import scipy 
from dataclasses import dataclass 

import matplotlib.pyplot as plt 
import matplotlib.dates as mdates
import matplotlib.cm as cm
import matplotlib.colors as mcolors 
from matplotlib.lines import Line2D
import matplotlib.patches as mpatches 
import matplotlib.ticker as mticker 

import astropy 
import astropy.units as u 
import astroquery.simbad
import astroquery.jplhorizons
import astroplan 
import pytz 
import timezonefinder as tzf 










def interpolate_on_unit_sphere(alt_coarse, az_coarse, times_coarse, freq_fine):
    """
    Interpolate angular coordinates on a sphere (such as RA/Dec or Lat/Long) 
    by converting them to Cartesian unit vectors (xyz) and interpolating 
    each vector component independently, and projecting the interpolated 
    vectors back onto the unit sphere.

    This avoids issues associated with directly interpolating angular
    coordinates, such as azimuth wrapping near 0/360 degrees and coordinate
    singularities near the poles or zenith.

    Parameters
    ----------
    alt_coarse : array-like
        Altitude or latitude-like angular coordinate in degrees.

    az_coarse : array-like
        Azimuth or longitude-like angular coordinate in degrees.

    times_coarse : array-like
        Array of times corresponding to the coarse angular samples.

    freq_fine : str
        Pandas frequency string specifying the interpolation cadence
        (e.g. "5min", "2h", "0.5D", etc).

    Returns
    -------
    times_fine : pandas.DatetimeIndex
        Fine interpolation time grid.

    alt_fine : ndarray
        Interpolated altitude values in degrees.

    az_fine : ndarray
        Interpolated azimuth values in degrees on the interval [0, 360).
    """

    # Convert alt/az to x/y/z 
    x_coarse = np.cos(alt_coarse*np.pi/180) * np.cos(az_coarse*np.pi/180)
    y_coarse = np.cos(alt_coarse*np.pi/180) * np.sin(az_coarse*np.pi/180)
    z_coarse = np.sin(alt_coarse*np.pi/180) 

    # Convert times to Julian dates for the interpolation 
    jd_coarse = astropy.time.Time(times_coarse).jd

    # Generate fine grid of times and Julian dates 
    times_fine = pd.date_range(times_coarse[0], times_coarse[-1], freq=freq_fine)
    jd_fine = astropy.time.Time(times_fine).jd

    # Interpolate x(t), y(t), and z(t) from coarse to fine grid using cubic interpolations 
    x_interp_func = scipy.interpolate.interp1d(jd_coarse, x_coarse, kind='cubic')
    y_interp_func = scipy.interpolate.interp1d(jd_coarse, y_coarse, kind='cubic')
    z_interp_func = scipy.interpolate.interp1d(jd_coarse, z_coarse, kind='cubic')
    x_fine = x_interp_func(jd_fine)
    y_fine = y_interp_func(jd_fine)
    z_fine = z_interp_func(jd_fine)

    # Normalize the new x/y/z so that it lands on a sphere of radius r=1 
    norm = np.sqrt(x_fine**2 + y_fine**2 + z_fine**2)
    x_fine = x_fine/norm 
    y_fine = y_fine/norm 
    z_fine = z_fine/norm 

    # Convert back to altitude and azimuth 
    alt_fine = np.arcsin(z_fine) * 180/np.pi
    az_fine = np.arctan2(y_fine, x_fine) *180/np.pi % 360
    return times_fine, alt_fine, az_fine 










# Create an Observor (either a location, like "Winer", or a latitude/longitude tuple)
def get_observer(observatory_name=None, lat_long_tuple=None, alias=None):
    """
    Create an astroplan Observer by either looking up an observatory by name, 
    or using a latitude/longitude location pair. 
    
    Input must be one of the following: 
        observatory_name 
        lat_long_tuple 
        lat_long_tuple AND alias 

    Parameters
    ----------
    observatory_name : str, optional
        Name of a known observatory (e.g., "Winer"). 
        Uses Astropy's site database to look up coordinates. 

    alias : str, optional 
        Custom label applied to a latitude / longitude tuple. 
        Use to name your observatory or location when using the latitude/longitude pair. 
        
    lat_long_tuple : tuple of float, optional
        Latitude and longitude in degrees as (lat, lon).
        Example: (51.2, -91.7)

    Returns
    -------
    astroplan.Observer
        Observer object with location and timezone set.

    Examples
    --------
    >>> get_observer(observatory_name="Winer")
    >>> get_observer(lat_long_tuple=(51.2, -91.7)) 
    >>> get_observer(lat_long_tuple=(51.2, -91.7), alias="My Custom Observatory Name")
    """

    if observatory_name is None and lat_long_tuple is None: 
        raise ValueError("Please provide either 'observatory_name' or 'lat_long_tuple'") 
    if observatory_name is not None and lat_long_tuple is not None: 
        raise ValueError("Cannot provide both 'observatory_name' AND 'lat_long_tuple'. Choose one or the other. ")

    # Look up latitude/longitude coords of a known observatory  
    if observatory_name is not None: 
        print(f"Looking up observatory by name: {observatory_name}")
        obs_loc = astropy.coordinates.EarthLocation.of_site(observatory_name)
        lat_long_tuple = (obs_loc.lat.deg, obs_loc.lon.deg)

    print(f"Using location to create Observer: {lat_long_tuple}")
    location = astropy.coordinates.EarthLocation(
        lat=lat_long_tuple[0]*u.deg,
        lon=lat_long_tuple[1]*u.deg,
        height=0*u.m) 
    
    # Use latitude/longitude provided and look up the local timezone at that location 
    timezone_str = tzf.TimezoneFinder().timezone_at(lat=lat_long_tuple[0], lng=lat_long_tuple[1])

    # Include observatory name in Observer object (i.e., "Winer")
    Observer = astroplan.Observer(location=location, timezone=timezone_str)
    if alias is not None: 
        Observer.name = alias 
    if alias is None: 
        Observer.name = observatory_name 

    # Save info string that can be included in the plot title 
    lat = Observer.location.lat.deg
    lon = Observer.location.lon.deg
    lat_str = f"{abs(lat):.2f}° {'N' if lat >= 0 else 'S'}"
    lon_str = f"{abs(lon):.2f}° {'E' if lon >= 0 else 'W'}"
    observer_coord_str = f"{lat_str}, {lon_str}" 
    Observer.coord_str = observer_coord_str
    print(f"Created observer with name {Observer.name} and location {Observer.coord_str}")
    
    return Observer 










@dataclass 
class Target: 
    ra: np.array 
    dec: np.array 
    times: np.array 
    name: str = "" 
    coord_str: str = "RA/dec unavailable" 





def get_target(target_name=None, target_radec_str=None, start_str='2025-12-31 12:00:00', num_days=365*2, freq_calc_radec="1D"):
    """
    Resolve a target's RA/dec coordinates for use in visibility calculations.

    Accepts either a target name (looked up automatically) or a direct RA/dec
    string. If a name is provided, Simbad is tried first (for fixed targets like
    stars and galaxies), falling back to JPL Horizons for solar system bodies.
    In both cases, returns a daily RA/dec array spanning 2 years from 2025-12-31.

    Parameters
    ----------
    target_name : str, optional
        Name of the target, e.g. "Vega", "M31", "Ceres", or a JPL Horizons
        numeric ID such as 599 for Jupiter. Mutually exclusive with
        target_radec_str.
    target_radec_str : str, optional
        RA/dec string in the format "HH MM SS +DD MM SS", e.g.
        "05 34 32.0 +22 00 52". Mutually exclusive with target_name.
    start_str: str, optional 
        Date and time (in UTC) to start calculating altitudes. 
        Default is midnight on December 31, 2025. 
        Example: '2025-12-31 12:00:00' 
    num_days: int, optional 
        Number of days from start to calculate altitudes. Default is 365*2, or two years. 
    radec_cadence: str, optional 
        Frequency to calculate the RA and dec of the target. Once per day is good for most objects, 
        but near earth asteroids need much faster cadence, such as 0.01 days. 
        "1D" = calculate RA and dec once per day, "3D" = once every 3 days, 
        "0.01D" = 100 times per day, etc 

    Returns
    -------
    Target
        A Target object with the following attributes:
            - ra : np.ndarray of RA values in degrees, one per day
            - dec : np.ndarray of Dec values in degrees, one per day
            - times : pd.DatetimeIndex of UTC timestamps, one per day
            - name : str, target name (if provided)
            - coord_str : str, formatted RA/dec string for plot titles
              (only set for fixed targets; moving targets change position
              over time so no single coordinate string is meaningful)

    Raises
    ------
    ValueError
        If both or neither of target_name and target_radec_str are provided.
        If target_name is ambiguous in JPL Horizons (e.g. "Jupiter" instead
        of the numeric ID 599).
        If the target cannot be resolved in either Simbad or JPL Horizons.

    Examples
    --------
    >>> target = get_target(target_name="Vega")
    >>> target = get_target(target_name=599)          # Jupiter by JPL ID
    >>> target = get_target(target_name="Ceres")      # falls back to Horizons
    >>> target = get_target(target_radec_str="05 34 32.0 +22 00 52")
    """

    # Helper func: format a coord nicely for plot title 
    def format_coord(ra, dec): 
        coord = astropy.coordinates.SkyCoord(ra=ra, dec=dec, unit="deg") 
        coord_str = coord.to_string('hmsdms', precision=1) 
        coord_str = coord_str.replace("h", ":")
        coord_str = coord_str.replace("m", ":", 1)
        coord_str = coord_str.replace("s", "", 1)
        coord_str = coord_str.replace("d", "°")
        coord_str = coord_str.replace("m", "\'")
        coord_str = coord_str.replace("s", "\"")
        return coord_str 
    
    # Calculate ra/dec of target once per day from December 31st until num_yrs (1 or 2) years ahead 
    start = pd.Timestamp(start_str, tz='UTC') 
    radec_times = pd.date_range(
        start=start,
        end = start + pd.Timedelta(days=num_days), 
        freq=freq_calc_radec, # 1D = calc ra/dec every day, 3D = every 3rd day, 10D = every 10th day, etc 
        tz="UTC", 
    )
    
    # Validate inputs
    if (target_name is None) == (target_radec_str is None):
        raise ValueError("Must provide either 'target_name' or 'target_radec_str' (but not both)")



    # RA/dec provided directly - always fixed
    if target_radec_str is not None:
        coord = astropy.coordinates.SkyCoord(target_radec_str, unit=(u.hourangle, u.deg))
        print(f"Used target_radec_str = {target_radec_str} to generate target coordinates")

        # Create array of repeated values so that it matches the moving output 
        ra_arr = np.full(len(radec_times), coord.ra.deg)
        dec_arr = np.full(len(radec_times), coord.dec.deg) 

        # Return Target object with formatted coord string but no name 
        target_coord_str = format_coord(ra_arr[0], dec_arr[0])
        return Target(ra=ra_arr, dec=dec_arr, times=radec_times, coord_str=target_coord_str)



    # Target name provided - try Simbad first, then Horizons
    if target_name is not None:

        # --- Try Simbad (fixed stars, galaxies, etc.) ---
        try:
            print(f"Looking up '{target_name}' in Simbad...")

            # Choose the Harvard mirror of simbad because the France one is down 
            my_simbad = astroquery.simbad.Simbad()
            my_simbad.server = "simbad.harvard.edu"

            result = my_simbad.query_object(target_name)
            if result is None:
                raise ValueError("Simbad returned no results")
            ra = float(result["ra"][0])
            dec = float(result["dec"][0])

            # Create array of repeated values so that it matches the moving output 
            ra_arr = np.full(len(radec_times), ra) 
            dec_arr = np.full(len(radec_times), dec)

            print(f"Retrieved '{target_name}' from Simbad") 
            
            # Return Target object with name and formatted coord str 
            target_coord_str = format_coord(ra_arr[0], dec_arr[0])
            return Target(ra=ra_arr, dec=dec_arr, times=radec_times, coord_str=target_coord_str, name=target_name)



        except Exception as e:
            print(f"Simbad lookup failed ({e}), trying JPL Horizons...")

        # --- Try Horizons (solar system bodies) ---
        try:
            jds = astropy.time.Time(radec_times).jd.tolist()
            ra, dec = [], []
            batch_size = 50 
            for i in range(0, len(jds), batch_size):
                batch = jds[i:i + batch_size]
                eph = astroquery.jplhorizons.Horizons(id=target_name, epochs=batch).ephemerides()
                ra.extend(eph["RA"])
                dec.extend(eph["DEC"])
            print(f"Retrieved '{target_name}' from JPL Horizons") 
            print(f"RA/dec calculated with cadence of {freq_calc_radec}")
            ra_arr = np.array(ra) 
            dec_arr = np.array(dec) 

            # Return Target object with name but no formatted coord str (because it moves) 
            return Target(ra=ra_arr, dec=dec_arr, times=radec_times, name=target_name)



        except Exception as e:
            # Catch the ambiguous name error specifically and give a helpful message
            if "Ambiguous" in str(e):
                raise ValueError(
                    f"Ambiguous target name '{target_name}' in JPL Horizons. "
                    f"Try using a numeric ID instead (e.g. 599 for Jupiter, 499 for Mars). "
                    f"Full error: {e}"
                ) from None
            raise ValueError(f"Could not resolve '{target_name}' in Simbad or JPL Horizons: {e}") from None










def calc_visibility(observer, target, freq_calc_altaz="60min", freq_interp_altaz="5min"):
    """
    Calculate the altitude of a target and the Sun over time for a given observer.

    1. Interpolate the target's RA/dec from daily grid onto freq_calc_altaz grid  
    2. Calculate altitude of target and sun at all times in freq_calc_altaz grid 
    3. Interpolates altitudes onto a finer grid using freq_interp_altaz for smoother plots 

    Parameters
    ----------
    observer : Observer
        Observer object containing the observer's location.
    target : Target
        Target object containing:
            - ra : np.ndarray of RA values in degrees, one per day
            - dec : np.ndarray of Dec values in degrees, one per day
            - times : pd.DatetimeIndex of UTC timestamps, one per day 
    freq_calc_altaz: str 
        How often it calculates the altitude (coarse grid)
        Ex: "10min" = calculate target and sun altitudes every 10 minutes 
    freq_interp_altaz: str 
        The grid it interpolates the altitude onto for plots (fine grid)
        so that it doesn't calculate the altitude as often and saves time 

    Returns
    -------
    datetimes_utc_1d : pd.DatetimeIndex
        UTC timestamps at 10-minute intervals spanning the full date range.
    target_alt_1d : np.ndarray
        Altitude of the target in degrees at each timestamp.
    sun_alt_1d : np.ndarray
        Altitude of the Sun in degrees at each timestamp.

    Notes
    -----
    Interpolating RA/dec linearly over 1-day intervals introduces negligible
    error for most solar system bodies. The Moon is an exception and may
    require a finer RA/dec grid for accurate results.
    """

    # Interpolate RA/dec onto altitude times grid 
    print(f"Interpolating RA/dec onto {freq_calc_altaz} grid...") 
    times_calc_alt, dec_calc_alt, ra_calc_alt = interpolate_on_unit_sphere(
        alt_coarse=target.dec, 
        az_coarse=target.ra, 
        times_coarse=target.times, 
        freq_fine=freq_calc_altaz
    )
    print(f"RA/dec interpolated onto {freq_calc_altaz} grid.") 

    # Calculate alt/az frame 
    print("Calculating altaz_frame...")
    altaz_frame = astropy.coordinates.AltAz(obstime=astropy.time.Time(times_calc_alt), location=observer.location)
    print("altaz_frame calculated.")

    # Calculate target 
    print(f"Calculating target altitudes on {freq_calc_altaz} grid...")
    target_coords = astropy.coordinates.SkyCoord(ra=ra_calc_alt, dec=dec_calc_alt, unit="deg").transform_to(altaz_frame)
    print(f"Target altitudes calculated on {freq_calc_altaz} grid.")

    # Interpolate target onto finer grid 
    print(f"Interpolating target altitudes onto {freq_interp_altaz} grid...") 
    datetimes_utc_1d, target_alt_1d, target_az_1d = interpolate_on_unit_sphere(
        alt_coarse=target_coords.alt.to_value(), 
        az_coarse=target_coords.az.to_value(), 
        times_coarse=times_calc_alt, 
        freq_fine=freq_interp_altaz, 
    )
    print(f"Target altitudes interpolated onto {freq_interp_altaz} grid.") 



    # Calculate sun and moon positions 
    print(f"Calculating sun and moon altitudes on {freq_calc_altaz} grid...")
    times = astropy.time.Time(times_calc_alt)
    sun  = astropy.coordinates.get_body('sun',  times)
    moon = astropy.coordinates.get_body('moon', times) 
    print(f"Sun and moon altitudes calculated on {freq_calc_altaz} grid.")

    # Calculate lunar phase angle 
    elongation = sun.separation(moon)
    phase_angle = 180 - elongation.deg 
    
    
    
    
    # Calculate sun 
    print(f"Calculating Sun altitudes on {freq_calc_altaz} grid...")
    sun_coords = astropy.coordinates.get_sun(astropy.time.Time(times_calc_alt)).transform_to(altaz_frame) 
    print(f"Sun altitudes calculated on {freq_calc_altaz} grid.")

    # Interpolate sun onto finer grid 
    print(f"Interpolating Sun altitudes onto {freq_interp_altaz} grid...")
    datetimes_utc_1d, sun_alt_1d, sun_az_1d = interpolate_on_unit_sphere(
        alt_coarse=sun_coords.alt.to_value(), 
        az_coarse=sun_coords.az.to_value(), 
        times_coarse=times_calc_alt, 
        freq_fine=freq_interp_altaz, 
    )
    print(f"Sun altitudes interpolated onto {freq_interp_altaz} grid.") 

    return datetimes_utc_1d, target_alt_1d, target_az_1d, sun_alt_1d 










def reshape_altitude(observer, times_1d, alt_1d):
    """
    Reshape a 1D array of altitudes into a 2D grid suitable for pcolormesh.

    Converts UTC times to the observer's local timezone, then maps each
    (date, time-of-day) pair to a position in a 2D grid where the x axis
    is date and the y axis is local time running from noon to noon rather
    than midnight to midnight. This noon-to-noon convention keeps each
    observing night in a single contiguous column rather than split across
    two calendar dates.

    Daylight savings time transitions are handled gracefully: 
    during spring-forward, the one missing hour maps to NaN in the grid; 
    during fall-back, the duplicate hour is overwritten with the later value. 

    Parameters
    ----------
    observer : Observer
        Observer object containing the observer's timezone.
    times_1d : pd.DatetimeIndex
        UTC timestamps at regular intervals (e.g. 10-minute spacing).
    alt_1d : np.ndarray
        Altitude values in degrees, one per timestamp in times_1d.

    Returns
    -------
    x_dates_1d : pd.DatetimeIndex
        Unique local dates, timezone-aware, for use as the pcolormesh x axis.
    y_times_1d : np.ndarray of pd.Timestamp
        Unique local times-of-day expressed as timestamps on an arbitrary
        reference date, running from noon to noon, for use as the pcolormesh
        y axis.
    alt_2d : np.ndarray
        2D array of shape (n_times_per_day, n_dates) containing altitude
        values in degrees. NaN where no data exists (e.g. DST spring-forward).

    Notes
    -----
    The reference date used for y_times_1d is arbitrary since only the time
    component is displayed on the plot axis.
    """
    # Convert to local time 
    local_times = times_1d.tz_convert(observer.timezone)

    # Create 1d arrays of dates and times (x and y axes on plot)
    unique_dates = np.unique(local_times.date)
    unique_times = np.unique(local_times.time) 

    # Roll times array over so that it goes noon-noon instead of midnight-midnight
    noon_idx = np.where(unique_times == dt.time(hour=12, minute=0, second=0, microsecond=0))[0]
    unique_times = np.roll(unique_times, -noon_idx)


    # Build lookup dictionaries for fast indexing
    date_to_idx = {d: i for i, d in enumerate(unique_dates)}
    hour_to_idx = {t: i for i, t in enumerate(unique_times)}

    # Initialize grid with NaN
    alt_2d = np.full((len(unique_times), len(unique_dates)), np.nan)

    # Fill grid
    for i, (lt, alt) in enumerate(zip(local_times, alt_1d)):
        row = hour_to_idx.get(lt.time())
        col = date_to_idx.get(lt.date())
        if row is not None and col is not None:
            alt_2d[row, col] = alt

    # Convert unique_dates and unique_times to things that can be plotted 
    x_dates_1d = pd.DatetimeIndex(unique_dates, tz=str(observer.timezone))
    # Reference date is arbitrary since we're only showing the time on the plot anyway 
    ref_date = pd.Timestamp("2025-12-15 00:00:00", tz=str(observer.timezone))  
    y_times_1d = np.array([
        ref_date + dt.timedelta(hours=t.hour + (24 if t.hour < 12 else 0), minutes=t.minute, seconds=t.second)
        for t in unique_times
    ])
    return x_dates_1d, y_times_1d, alt_2d 










# Add a box inside the colorbar to show the range of values it reaches, while keeping the vmin and vmax of the plot the same 
def add_colorbar_range(cbar_min, cbar_max, img_min, img_max, mappable): 

    # Initialize colorbar, remove default border     
    cbar = plt.colorbar(mappable=mappable, aspect=15, pad=0.005)
    cbar.outline.set_visible(False)

    # Y axis uses data coords; x axis uses fig coords (0=left side, 1=right side), but without needing to transform 
    cbar_ax = cbar.ax
    cbar_ax.set_ylim(cbar_min, cbar_max)
    cbar_ax.set_xlim(0, 1)
    
    # Create white regions to block the unreached colors
    gap_width = 0.1
    bottom_left_blocker = mpatches.Rectangle( 
        xy=(0, cbar_min), 
        width=gap_width, 
        height=img_min-cbar_min, 
        facecolor="white", 
        linewidth=0, 
        edgecolor="none", 
        zorder=3, 
    )
    cbar_ax.add_patch(bottom_left_blocker)

    bottom_right_blocker = mpatches.Rectangle( 
        xy=(1-gap_width, cbar_min), 
        width=gap_width, 
        height=img_min-cbar_min, 
        facecolor="white", 
        linewidth=0, 
        edgecolor="none", 
        zorder=3, 
    )
    cbar_ax.add_patch(bottom_right_blocker)

    top_left_blocker = mpatches.Rectangle( 
        xy=(0, img_max), 
        width=gap_width, 
        height=cbar_max-img_max, 
        facecolor="white", 
        linewidth=0, 
        edgecolor="none", 
        zorder=3, 
    )
    cbar_ax.add_patch(top_left_blocker)

    top_right_blocker = mpatches.Rectangle( 
        xy=(1-gap_width, img_max), 
        width=gap_width, 
        height=cbar_max-img_max, 
        facecolor="white", 
        linewidth=0, 
        edgecolor="none", 
        zorder=3, 
    )
    cbar_ax.add_patch(top_right_blocker)

    # Black border around highlighted region
    border_left_offset = 0.02
    border = mpatches.Rectangle(
        xy=(border_left_offset, img_min), 
        width=1-2*border_left_offset, 
        height=img_max-img_min, 
        facecolor="none", 
        linewidth=1.25, 
        edgecolor="black", 
        zorder=4, 
    )
    cbar_ax.add_patch(border)

    # Remove ticks (they look like minus signs)  
    cbar_ax.tick_params(axis='both', length=0)

    return cbar 










def plot_visibility(
        x_dates_1d, 
        y_times_1d, 
        target_alt_2d, 
        sun_alt_2d, 
        target, 
        observer, 
        target_min_alt=25, 
        sun_max_alt=-6
    ):
    """
    Plot a 2D visibility map showing when a target is observable over a two-year period.

    The x axis represents date and the y axis represents local time of day,
    running from noon to noon to keep each observing night in a single contiguous
    column. The plot consists of three layered components:

    1. **Twilight background**
       Colored bands indicating solar altitude ranges:
       - Full night:              Sun < -18°
       - Astronomical twilight:  -18° ≤ Sun < -12°
       - Nautical twilight:      -12° ≤ Sun < -6°
       - Civil twilight:          -6° ≤ Sun < 0°
       - Civil daylight:           0° ≤ Sun < 6°
       - Nautical daylight:        6° ≤ Sun < 12°
       - Astronomical daylight:   12° ≤ Sun < 18°
       - Full day:               Sun ≥ 18°

    2. **Target visibility mask**
       Semi-transparent black overlay showing when the target is above
       `target_min_alt`, regardless of Sun position. A solid black contour
       marks the boundary.

    3. **Target altitude colormap**
       Grayscale shading showing the target's altitude, masked to only appear
       where both conditions are met:
       - target_alt > target_min_alt (target is above minimum altitude)
       - sun_alt <= sun_max_alt (Sun is below the maximum allowed altitude)
       A red contour marks the boundary of this region, and a dashed green
       line on the colorbar indicates the target's maximum altitude.

    Parameters
    ----------
    x_dates_1d : pd.DatetimeIndex
        Timezone-aware dates for the x axis, one per day.
    y_times_1d : np.ndarray of pd.Timestamp
        Local times-of-day for the y axis, running noon to noon, expressed
        as timestamps on an arbitrary reference date.
    target_alt_2d : np.ndarray
        2D array of shape (n_times_per_day, n_dates) containing target
        altitude in degrees.
    sun_alt_2d : np.ndarray
        2D array of shape (n_times_per_day, n_dates) containing Sun
        altitude in degrees.
    target : Target
        Target object providing target.name and target.coord_str for the
        plot title.
    observer : Observer
        Observer object providing observer.name, observer.coord_str, and
        observer.timezone for the plot title and y axis label.
    target_min_alt : float, optional
        Minimum target altitude in degrees to consider the target observable.
        Default is 25°.
    sun_max_alt : float, optional
        Maximum Sun altitude in degrees to consider it sufficiently dark.
        Default is -6° (civil twilight).

    Returns
    -------
    fig : matplotlib.figure.Figure
        The completed figure, which can be saved or displayed by the caller.

    Example
    -------
    >>> datetimes_utc_1d, target_alt_1d, sun_alt_1d = src.calc_visibility(observer, target)
    >>> x_dates, y_times, sun_alt_2d = src.reshape_altitude(observer, datetimes_utc_1d, sun_alt_1d)
    >>> x_dates, y_times, target_alt_2d = src.reshape_altitude(observer, datetimes_utc_1d, target_alt_1d)
    >>> fig = src.plot_visibility(x_dates, y_times, target_alt_2d, sun_alt_2d, target, observer)
    """

    # Create figure 
    fig, ax = plt.subplots(figsize=(16,10))

    # X-axis: Dates   
    ax.set_xlabel("Date of observation") 
    ax.set_xlim(x_dates_1d[0], x_dates_1d[-1]) 
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %d\n%Y'))
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=8, maxticks=20))



    # Y-axis: Local time  
    def time_formatter(x, pos):
        var = mdates.num2date(x, tz=pytz.timezone(str(observer.timezone)))
        hour = var.hour % 12
        if hour == 0:
            hour = 12
        suffix = "AM" if var.hour < 12 else "PM"
        return f"{hour} {suffix}"
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(time_formatter))
    ax.set_ylabel(f"Local time ({str(observer.timezone)})") 
    ax.yaxis.set_major_locator(mdates.HourLocator(interval=2)) 
    ax.yaxis.set_minor_locator(mdates.HourLocator(interval=1)) 

    # Title    
    ax.set_title(f"Observer: {observer.name} ({observer.coord_str}) \nTarget: {target.name} ({target.coord_str})")



    # 1: Twilight levels (ignore target)
    levels = [-90, -18, -12, -6, 0, 6, 12, 18, 90]
    base_night = mcolors.to_rgba("cornflowerblue")
    base_day = mcolors.to_rgba("gold")
    colors = [
        (*base_night[:3], 1.0),
        (*base_night[:3], 0.7),
        (*base_night[:3], 0.4),
        (*base_night[:3], 0.2),
        (*base_day[:3], 0.2),
        (*base_day[:3], 0.4),
        (*base_day[:3], 0.7),
        (*base_day[:3], 1.0),
    ]

    # Interior: blue to yellow background gradient 
    twilight_levels_plot = ax.contourf(
        x_dates_1d,
        y_times_1d,
        sun_alt_2d, 
        levels=levels,
        colors=colors, 
    )

    # Color bar 
    twilight_cbar = plt.colorbar(mappable=twilight_levels_plot, pad=-0.06)
    twilight_cbar.ax.text(0.5, -60, "Night", fontsize=10, rotation=90, ha="center", va="center")
    twilight_cbar.ax.text(0.5, -15, "Astro", fontsize=10, rotation=90, ha="center", va="center")
    twilight_cbar.ax.text(0.5, -9, "Nautical", fontsize=10, rotation=90, ha="center", va="center")
    twilight_cbar.ax.text(0.5, -3, "Civil", fontsize=10, rotation=90, ha="center", va="center")
    twilight_cbar.ax.text(0.5, 3, "Civl", fontsize=10, rotation=90, ha="center", va="center")
    twilight_cbar.ax.text(0.5, 9, "Nautical", fontsize=10, rotation=90, ha="center", va="center")
    twilight_cbar.ax.text(0.5, 15, "Astro", fontsize=10, rotation=90, ha="center", va="center")
    twilight_cbar.ax.text(0.5, 60, "Day", fontsize=10, rotation=90, ha="center", va="center")
    twilight_cbar.ax.set_xlabel("Sun \naltitude \n(deg)")
    twilight_cbar.ax.xaxis.set_label_position('bottom')

    # 2: Target visibility binary (ignore sun, just show if the target is up or not)

    # Interior: use low alpha so that you can see the twilight colors through it 
    levels = [target_min_alt, 90] 
    colors = [(*mcolors.to_rgba("black")[:3], 0.15)]
    ax.contourf(
        x_dates_1d,
        y_times_1d,
        target_alt_2d,  
        levels=levels,
        colors=colors, 
    )

    # Border: 
    ax.contour(
        x_dates_1d,
        y_times_1d,
        target_alt_2d,  
        levels=levels,
        colors="black", 
        linewidths=1, 
        zorder=5, 
    )



    # 3: Target altitude colormap 

    # Display altitude only where target is up and sun is down
    visible = (target_alt_2d > target_min_alt) & (sun_alt_2d <= sun_max_alt)

    # Mask values that should not be displayed
    Z = np.ma.masked_where(~visible, target_alt_2d)

    # Contour levels every n_spacing  degrees 
    n_spacing = 5 # degrees 
    levels = np.arange(0, 90.001, n_spacing)

    # Filled contours
    target_alt_plot = ax.contourf(
        x_dates_1d,
        y_times_1d,
        Z,
        levels=levels,
        cmap="nipy_spectral",
        vmin=0,
        vmax=90,
        zorder=4,
    )

    # Colorbar     
    target_cbar = add_colorbar_range(cbar_min=0, cbar_max=90, img_min=np.nanmin(Z), img_max=np.nanmax(Z), mappable=target_alt_plot)
    target_cbar.ax.set_xlabel("Target \naltitude \n(deg)")
    target_cbar.ax.xaxis.set_label_position('bottom')



    # Add red contour around visibile region to make it pop more 
    ax.contour(
        x_dates_1d,
        y_times_1d,
        visible.astype(int),
        levels=[0.5],
        colors="red",
        linewidths=2,
        zorder=6
    )
    
    # Create "fake"/unplotted objects to display in the legend 
    legend_elements = [
        mpatches.Patch(
            facecolor=(0, 0, 0, 0.2),  # RGBA: transparent fill only
            edgecolor="black",
            linewidth=1.5,
            label=f"Target >{target_min_alt}°"
        ), 
        Line2D([0], [0], color='red', lw=2, label=f"Target >{target_min_alt}° \nand Sun <{sun_max_alt}°"),
    ]
    ax.legend(handles=legend_elements, loc='upper right').set_zorder(8)
    
    # Force gridlines to appear above everything 
    ax.grid(color="black", lw=0.5, alpha=0.5)
    ax.xaxis.set_zorder(7)
    ax.yaxis.set_zorder(7)

    return fig 













