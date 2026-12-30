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
import matplotlib.patches as mpatches 
import matplotlib.ticker as mticker 
from mpl_toolkits.axes_grid1 import make_axes_locatable

import astropy 
import astropy.units as u 
import astroquery.simbad
import astroquery.jplhorizons
import astroplan 
import pytz 
import timezonefinder as tzf 
import time










def interpolate_on_unit_sphere(jd_coarse, alt_coarse, az_coarse, samples_per_day_fine):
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
    jd_coarse : array 
        Array of julian dates, sampled at the coarse frequency 

    alt_coarse : array 
        Array of altitude/latitude/declination sampled at the coarse frequency, in degrees 

    az_coarse : array 
        Array of azimuth/longitude/right ascension sampled at the coarse frequency, in degrees 

    samples_per_day_fine : float 
        The number of samples per day that you want the fine grid to have. 
        Example: if you want every 30 minutes, use `samples_per_day_fine`=48 

    Returns
    -------
    jd_fine : array 
        Array of interpolated julian dates, sampled at the fine frequency  

    alt_fine : array
        Array of interpolated altitude/latitude/declination sampled at the fine frequency, in degrees 

    az_fine : array
        Array of interpolated azimuth/longitude/right ascension sampled at the fine frequency, in degrees 
    """

    # Convert alt/az to x/y/z 
    x_coarse = np.cos(alt_coarse*np.pi/180) * np.cos(az_coarse*np.pi/180)
    y_coarse = np.cos(alt_coarse*np.pi/180) * np.sin(az_coarse*np.pi/180)
    z_coarse = np.sin(alt_coarse*np.pi/180) 

    # Subtract a constant value from all JD's so that they range from 0 to 730, rather than 2,000,000 to 2,000,730 
    # This is necessary in order to prevent floating point precision from creating times that are not exactly what they should be 
    t0 = jd_coarse[0]
    jd_coarse_relative = jd_coarse - t0
    jd_fine_relative = np.arange(
        jd_coarse_relative[0],
        jd_coarse_relative[-1],
        1 / samples_per_day_fine
    )
    
    # Interpolate x(t), y(t), and z(t) from coarse to fine grid using cubic interpolations 
    x_interp_func = scipy.interpolate.interp1d(jd_coarse_relative, x_coarse, kind='cubic')
    y_interp_func = scipy.interpolate.interp1d(jd_coarse_relative, y_coarse, kind='cubic')
    z_interp_func = scipy.interpolate.interp1d(jd_coarse_relative, z_coarse, kind='cubic')

    # Use relative JD in the interpolation 
    x_fine = x_interp_func(jd_fine_relative)
    y_fine = y_interp_func(jd_fine_relative)
    z_fine = z_interp_func(jd_fine_relative)
        
    # Normalize the new x/y/z so that it lands on a sphere of radius r=1 
    norm = np.sqrt(x_fine**2 + y_fine**2 + z_fine**2)
    x_fine = x_fine/norm 
    y_fine = y_fine/norm 
    z_fine = z_fine/norm 

    # Convert from relative JD back to actual JD 
    jd_fine = jd_fine_relative + t0
    
    # Convert back to altitude and azimuth 
    alt_fine = np.arcsin(z_fine) * 180/np.pi
    az_fine = np.arctan2(y_fine, x_fine) *180/np.pi % 360

    return jd_fine, alt_fine, az_fine 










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
    Observer : astroplan.Observer
        Observer object with the following important properties: 
        - observer.name 
        - observer.location.lat.deg 
        - observer.location.lon.deg 
        - observer.coord_str 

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

    print("\n")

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
    print("\n")
    return Observer 







def get_target(
        simbad_name = None, 
        JPL_horizons_name = None, 
        radec_str = None, 
        radec_tuple_deg = None, 
        start_str='2026-01-01 12:00:00', 
        end_str='2027-12-31 12:00:00', 
        freq_calc_radec="1D", 
        alias = None, 
    ): 
    """
    Retrieve a target using one of four available input methods.

    Exactly one of the following target identification methods must be
    provided: `simbad_name`, `JPL_horizons_name`, `radec_str`, or
    `radec_tuple_deg`. All other identification parameters should be left
    as `None`.

    Parameters
    ----------
    simbad_name : str, optional
        Name of the target to search for in the SIMBAD astronomical
        database. The target's right ascension and declination are
        retrieved from SIMBAD. For example: `"Achernar"` 

    JPL_horizons_name : str, optional
        Name or identifier of the target to search for in JPL Horizons. 
        For example: `"499"` 
        An ephemeris spanning `start_str` to `end_str` 
        is retrieved, with coordinates calculated at the 
        cadence specified by `freq_calc_radec`.

    radec_str : str, optional
        Right ascension and declination provided as a single string
        in sexagesimal format. 
        For example: `"01 37 42.84548 -57 14 12.3101"`.

    radec_tuple_deg : tuple of float, optional
        Right ascension and declination provided as a tuple of
        decimal-degree values, in the order `(RA, Dec)`.
        For example: `(24.4285, -57.23675)`.

    start_str : str, default='2026-01-01 12:00:00'
        Start date and time for the JPL Horizons ephemeris, in
        a format accepted by JPL Horizons.

    end_str : str, default='2027-12-31 12:00:00'
        End date and time for the JPL Horizons ephemeris, in
        a format accepted by JPL Horizons.

    freq_calc_radec : str, default='1D'
        Time interval between successive ephemeris coordinate
        calculations. Uses Astropy time quantity formatting.
        Examples include `"1D"` (once per day), `"3D"` (once
        every three days), and `"2h"` (once every two hours).

    alias : str, optional
        Alternative name to assign to the target. If provided,
        this name is used for display purposes, such as plot labels,
        instead of the original search name or identifier.

    Returns
    -------
    ephem : astropy.table.Table
        Table containing the target's ra/dec positions over time 

    Raises
    ------
    ValueError
        If zero or more than one target identification method is
        provided.

    Examples
    --------
    >>> get_target(simbad_name="Achernar")
    >>> get_target(JPL_horizons_name="499")
    >>> get_target(JPL_horizons_name="499", alias="Mars")
    >>> get_target(radec_str="01 37 42.84548 -57 14 12.3101")
    >>> get_target(radec_tuple_deg=(24.4285, -57.23675))
    """


    # Make sure that only 1 (no less, no more) of the possible inputs has been used 
    if sum(x is not None for x in (simbad_name, JPL_horizons_name, radec_str, radec_tuple_deg)) != 1:
        raise ValueError("Exactly one target input must be provided.") 

    print("\n")

    # Decide on the dates/times to calculate the RA/dec on 
    start = pd.Timestamp(start_str, tz='UTC') 
    end = pd.Timestamp(end_str, tz='UTC')
    radec_times = pd.date_range(
        start = start,
        end = end, 
        freq = freq_calc_radec, # 1D = calc ra/dec every day, 3D = every 3rd day, 10D = every 10th day, etc 
        tz="UTC", 
    )
    num_points = len(radec_times)



    # Simbad 
    if simbad_name is not None: 
        print(f"Fixed target: Looking up target name '{simbad_name}' in SIMBAD to generate target coordinates")

        astroquery.simbad.conf.servers_list.append("simbad.idia.ac.za")
        my_simbad = astroquery.simbad.Simbad()

        # Switch to one of the other mirrors (uncomment one of these)
        my_simbad.server = "simbad.harvard.edu" # Harvard mirror 
        # my_simbad.server = "simbad.idia.ac.za" # South Africa mirror 

        result = my_simbad.query_object(simbad_name)

        if result is None:
            raise ValueError("Simbad returned no results")

        ra = float(result["ra"][0])
        dec = float(result["dec"][0]) 

        if alias is None: 
            alias = simbad_name 

        

    # JPL Horizons  
    if JPL_horizons_name is not None: 
        print(f"Moving target: Looking up target name '{JPL_horizons_name}' in JPL Horizons to generate target ephemeris")

        # Estimate how long it will take to calculate 
        slope = 0.002618 
        intercept = 0.4381
        estimated_time = num_points * slope + intercept
        duration_days = (end - start).total_seconds() / 86400

        # Display a calculation summary
        print(f"""
Ephemeris Calculation Summary
-----------------------------
Date range:             {start_str} to {end_str}
Number of days:         {duration_days} days 
Calculation cadence:    {freq_calc_radec}
Total points:           {num_points:,}
Estimated run time:     {estimated_time:.1f} seconds
            """)

        # Warn the user if the estimated calculation time is too long
        if estimated_time > 20:

            print(f"""
Long Calculation Warning
----------------------------

This calculation is estimated to take approximately {estimated_time:.1f} seconds.

Before proceeding, consider whether you really need this many ephemeris points.
Depending on what you're trying to accomplish, one of the following alternatives
might give you everything you need while significantly reducing the calculation time.

Possible alternatives:

• For a general overview of target visibility over a long period:
    Consider using a less frequent cadence, such as '1D' or '3D'.
    This calculates the target's position once per day or once every three days,
    rather than at your current cadence of '{freq_calc_radec}'. 
    The position of the target will be interpolated onto a finer grid for plotting. 

• For precise planning of a particular observing window:
    Keep your current cadence, but consider shortening the date range.
    For example, instead of calculating the ephemeris for {duration_days} days, 
    you could calculate it over a shorter period, such as 30 days. 

• If you do need this level of precision over the entire date range:
    That's completely fine! You can proceed with the calculation as requested.
    Just be aware that it may take a while.
                """)

        # Retrieve the ephemeris from JPL Horizons 
        epochs = {
            'start': start_str,
            'stop': end_str,
            'step': freq_calc_radec 
        }
        ephem = astroquery.jplhorizons.Horizons(
            id=JPL_horizons_name,
            epochs=epochs
        ).ephemerides() 

        # ephem['datetime_test'] = radec_times 

        print("Target created successfully.")
        print("\n")
        return ephem 



    # Use RA/declination coordinate provided 
    if radec_str is not None: 
        print(f"Fixed target: Using radec_str='{radec_str}' to generate target coordinates")
        coord = astropy.coordinates.SkyCoord(radec_str, unit=(u.hourangle, u.deg)) 
        ra = coord.ra.deg 
        dec = coord.dec.deg 



    if radec_tuple_deg is not None: 
        print(f"Fixed target: Using radec_tuple_deg='{radec_tuple_deg}' to generate target coordinates")
        coord = astropy.coordinates.SkyCoord(radec_tuple_deg[0], radec_tuple_deg[1], unit=(u.deg, u.deg))
        ra = coord.ra.deg 
        dec = coord.dec.deg 



    # If it hasn't already returned an ephemeris from JPL horizons, 
    # construct a table with all of the same columns but for a fixed target. 
    ephem = astropy.table.Table()
    ephem['targetname'] = [alias] * num_points 
    ephem['datetime_str'] = radec_times.strftime('%Y-%b-%d %H:%M').to_numpy()
    # ephem['datetime_test'] = radec_times 
    ephem['datetime_jd'] = astropy.time.Time(radec_times.to_pydatetime()).jd
    ephem['RA'] = np.full(num_points, ra)
    ephem['DEC'] = np.full(num_points, dec)
    ephem['RA_rate'] = np.zeros(num_points)
    ephem['DEC_rate'] = np.zeros(num_points)
    ephem['datetime_jd'].unit = 'd'
    ephem['RA'].unit = 'deg'
    ephem['DEC'].unit = 'deg'
    ephem['RA_rate'].unit = 'arcsec / h'
    ephem['DEC_rate'].unit = 'arcsec / h'
    print("Target created successfully.")
    print("\n")
    return ephem 















# Rewrite docstring here 
def calc_visibility(observer, target, samples_per_day_calc_altaz=24, samples_per_day_interp_altaz=24*12):
    """
    Calculate the altitude of a target and the Sun over time for a given observer.

    1. Interpolate the target's RA/dec from input grid onto samples_per_day_calc_altaz grid  
    2. Calculate alt/az of target, sun, and moon at all times in samples_per_day_calc_altaz grid 
    3. Interpolates alt/az values onto a finer grid using samples_per_day_interp_altaz for smoother plots 

    Parameters
    ----------
    observer : astroplan.Observer
        Observer object created using `get_observer` 

    target : astropy.table.Table 
        Astropy Table containing the following columns: 
            target["datetime_jd"]: Julian dates that the target's RA/dec have been calculated on 
            target["DEC"]: Target's declination values, in degrees, sampled at the times in the `datetime_jd` column 
            target["RA"]: Target's right ascension values, in degrees, sampled at the times in the `datetime_jd` column

    samples_per_day_calc_altaz : float 
        How often to calculate the alt/az of the target, sun and moon, in samples per day. 
        Example: if you want every 30 minutes, use `samples_per_day_calc_altaz`=48 

    samples_per_day_interp_altaz : float  
        Frequency to interpolate the alt/az values onto. Makes the final plot appear smoother. 
        Example: if you want every 2 minutes, use `samples_per_day_interp_altaz`=24*30  

    Returns
    -------
    result : astropy.table.Table 
        Astropy Table containing the following columns: 
            result['datetime_jd': Julian dates that the values have been interpolated onto 
            result['target_alt']: Target altitude values  
            result['target_az']: Target azimuth values 
            result['sun_alt']: Sun altitude values  
            result['sun_az']: sun azimuth values 
            result['moon_alt']: Moon altitude values 
            result['moon_az']: Moon azimuth values 
    """

    print("\n")

    # Interpolate RA/dec onto altitude times grid 
    start_time = time.perf_counter()
    print(f"Interpolating RA/dec onto grid with {samples_per_day_calc_altaz} samples per day...") 
    jd_calc_alt, dec_calc_alt, ra_calc_alt = interpolate_on_unit_sphere(
        jd_coarse=target["datetime_jd"], 
        alt_coarse=target["DEC"], 
        az_coarse=target["RA"], 
        samples_per_day_fine=samples_per_day_calc_altaz
    )
    end_time = time.perf_counter() 
    print(f"RA/dec interpolated onto grid with {samples_per_day_calc_altaz} samples per day. (Elapsed: {end_time-start_time:.3f} sec)") 
    print("\n")

    # Calculate alt/az frame 
    start_time = time.perf_counter()
    print("Calculating altaz_frame...")
    altaz_frame = astropy.coordinates.AltAz(
        obstime=astropy.time.Time(jd_calc_alt, format='jd'),
        location=observer.location
    ) 
    end_time = time.perf_counter() 
    print(f"altaz_frame calculated (Elapsed: {end_time-start_time:.3f} sec)")
    print("\n")

    # Calculate target 
    start_time = time.perf_counter()
    print(f"Calculating target altitudes on grid with {samples_per_day_calc_altaz} samples per day...")
    target_coords = astropy.coordinates.SkyCoord(ra=ra_calc_alt, dec=dec_calc_alt, unit="deg").transform_to(altaz_frame)
    end_time = time.perf_counter() 
    print(f"Target altitudes calculated on grid with {samples_per_day_calc_altaz} samples per day. (Elapsed: {end_time-start_time:.3f} sec)")
    print("\n")

    # Interpolate target onto finer grid 
    start_time = time.perf_counter()
    print(f"Interpolating target altitudes onto grid with {samples_per_day_interp_altaz} samples per day...") 
    jd_1d, target_alt_1d, target_az_1d = interpolate_on_unit_sphere(
        jd_coarse=jd_calc_alt, 
        alt_coarse=target_coords.alt.to_value(), 
        az_coarse=target_coords.az.to_value(), 
        samples_per_day_fine=samples_per_day_interp_altaz, 
    )
    end_time = time.perf_counter() 
    print(f"Target altitudes interpolated onto grid with {samples_per_day_interp_altaz} samples per day. (Elapsed: {end_time-start_time:.3f} sec)") 
    print("\n")

    # Calculate sun and moon positions 
    start_time = time.perf_counter() 
    print(f"Calculating sun and moon altitudes on grid with {samples_per_day_calc_altaz} samples per day...")
    times_calc_alt = astropy.time.Time(jd_calc_alt, format='jd')
    sun  = astropy.coordinates.get_body('sun',  times_calc_alt).transform_to(altaz_frame) 
    moon = astropy.coordinates.get_body('moon', times_calc_alt).transform_to(altaz_frame) 
    end_time = time.perf_counter() 
    print(f"Sun and moon altitudes calculated on grid with {samples_per_day_calc_altaz} samples per day. (Elapsed: {end_time-start_time:.3f} sec)")
    print("\n")

    # Interplate sun and moon onto finer grid 
    start_time = time.perf_counter() 
    print(f"Interpolating sun and moon positions onto grid with {samples_per_day_interp_altaz} samples per day...")
    _, sun_alt_1d, sun_az_1d = interpolate_on_unit_sphere(
        jd_coarse=jd_calc_alt, 
        alt_coarse=sun.alt.to_value(), 
        az_coarse=sun.az.to_value(), 
        samples_per_day_fine=samples_per_day_interp_altaz, 
    )
    _, moon_alt_1d, moon_az_1d = interpolate_on_unit_sphere(
            jd_coarse=jd_calc_alt, 
            alt_coarse=moon.alt.to_value(), 
            az_coarse=moon.az.to_value(), 
            samples_per_day_fine=samples_per_day_interp_altaz, 
        )
    end_time = time.perf_counter() 
    print(f"Sun and moon positions interpolated onto grid with {samples_per_day_interp_altaz} samples per day. (Elapsed: {end_time-start_time:.3f} sec)")
    print("\n")

    # Return: sun posititon, moon position, target position, (alt and az for each), jd, times that can be plotted 
    # (Add that last column to target as well)

    result = astropy.table.Table({
        'datetime_jd': jd_1d,
        'target_alt': target_alt_1d,
        'target_az': target_az_1d,
        'sun_alt': sun_alt_1d,
        'sun_az': sun_az_1d,
        'moon_alt': moon_alt_1d,
        'moon_az': moon_az_1d
    }) 
    print("Finished calculating visibility.")
    print("\n") 
    return result  








def reshape_altitude(jd_1d, observer, arr_1d): 
    """ 
    Reshape a 1-dimensional array, such as an array of altitudes, into a two-dimensional 
    array where the x-axis is date and the y-axis is time. 

    Parameters
    ----------
    jd_1d : array 
        1-dimensional array of Julian dates. I.e., from result["datetime_jd"] if 
        result = calc_visibility(...) 

    observer : Observer
        Observer object containing the observer's timezone as observer.timezone. 

    arr_1d : np.ndarray
        Input array. 1-dimensional. Each value corresponds to a timestamp in jd_1d.
    
    Returns
    -------
    x_dates_1d : pd.DatetimeIndex
        Unique local dates, timezone-aware, for use as the pcolormesh x axis. 

    y_times_1d : np.ndarray of pd.Timestamp
        Unique local times-of-day expressed as timestamps on an arbitrary
        reference date, running from noon to noon, for use as the pcolormesh
        y axis. Note: expressed as times relative to midnight on Jan 1, 2000. 
        Since when we plot them, we will take the time component, the date 
        chosen as the reference date is arbitary. 
        
    arr_2d : np.ndarray
        Output array, after re-shaping into a two dimensional array of shape 
        (len(x_dates_1d), len(y_times_1d)). NaN where no data exists 
        (for example, because of Daylight Savings Time).

    """
    # Convert JD to UTC 
    times_utc = astropy.time.Time(jd_1d, format='jd', scale='utc').to_datetime()
    times_utc = pd.DatetimeIndex(times_utc).tz_localize('UTC')

    # Round to nearest millisecond 
    times_utc = times_utc.round('ms')

    # Convert UTC timestamps to local time
    local_times = times_utc.tz_convert(observer.timezone) 

    # Subtract 12 hours from all timestamps 
    # fake_times = local_times - pd.Timedelta(hours=12)
    fake_times = local_times 

    # Find unique dates and times 
    unique_dates = np.unique(fake_times.date)
    unique_times = np.unique(fake_times.time) 

    # Construct a 2d array full of nans 
    arr_2d = np.full((len(unique_times), len(unique_dates)), np.nan)

    # Iterate over all points in the input array 
    for i in range(len(arr_1d)): 
        specific_time = fake_times[i] 
        specific_alt = arr_1d[i]

        # Find the location in arr_2d that corresponds to the chosen time 
        ind_date = np.where(unique_dates == specific_time.date())[0][0]  
        ind_time = np.where(unique_times == specific_time.time())[0][0] 

        # Assign the correct value 
        arr_2d[ind_time, ind_date] = specific_alt 

    # Convert unique_dates and unique_times to things that can be plotted 
    x_dates_1d = pd.DatetimeIndex(unique_dates, tz=str(observer.timezone))

    # Reference date is arbitrary since we're only showing the time on the plot anyway 
    ref_date = pd.Timestamp("2000-01-01 00:00:00", tz=str(observer.timezone))  
    y_times_1d = np.array([
        ref_date + dt.timedelta(hours=t.hour, minutes=t.minute, seconds=t.second)
        for t in unique_times
    ]) 
    
    return x_dates_1d, y_times_1d, arr_2d 











# Add a box inside the colorbar to show the range of values it reaches, while keeping the vmin and vmax of the plot the same 
def add_colorbar_range(
    cbar_min,
    cbar_max,
    img_min,
    img_max,
    mappable,
    cax, 
    fig, 
):

    # Initialize colorbar, remove default border 
    cbar = fig.colorbar(
        mappable=mappable,
        cax=cax,
        aspect=15,
    ) 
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
        observer, 
        target, 
        target_min_alt=25, 
        sun_max_alt=-6, 
        include_twilight_bg=True, 
        highlight_night=True, 
        highlight_target_above_horizon=True, 
        show_target_altitude=True, 
        discrete_or_contour="contour"
    ):
    """
    Create a 2D visibility map showing when an astronomical target is observable.

    The x-axis represents the date, and the y-axis represents local time of day.
    Each column spans noon to noon so that an observing night remains within a
    single column. The plot can display twilight levels, highlight nighttime
    observing conditions, and show the target's altitude when it meets the
    specified visibility constraints.

    Plot components
    ---------------
    The plot is constructed from the following components:

    1. Figure setup
       Initialize the figure, axes, labels, and axis formatting.

    2. Twilight background
       Display the Sun's altitude using a blue-to-yellow colormap, with
       boundaries corresponding to the following twilight levels:

       - Full night:               Sun < -18°
       - Astronomical twilight:   -18° ≤ Sun < -12°
       - Nautical twilight:       -12° ≤ Sun < -6°
       - Civil twilight:           -6° ≤ Sun < 0°
       - Civil daylight:            0° ≤ Sun < 6°
       - Nautical daylight:         6° ≤ Sun < 12°
       - Astronomical daylight:    12° ≤ Sun < 18°
       - Full daylight:           Sun  ≥ 18°

       This component can be disabled with ``include_twilight_bg=False``.
       The display can use either discrete color regions or smooth contours,
       controlled by ``discrete_or_contour``.

    3. Nighttime highlight
       Highlight the region where the Sun is below the specified maximum
       altitude (``sun_max_alt``), indicating sufficiently dark conditions
       for observing. The default threshold is -6°.

       Changing ``sun_max_alt`` expands or contracts the highlighted region.
       This component can be disabled with ``highlight_night=False``.

    4. Target visibility highlight
       Highlight the region where the target's altitude exceeds the specified
       minimum altitude (``target_min_alt``). The default threshold is 25°.

       Changing ``target_min_alt`` expands or contracts the highlighted region.
       This component can be disabled with ``highlight_target_above_horizon=False``.

    5. Target altitude colormap
       Display the target's altitude within the region satisfying both the
       nighttime and target-altitude constraints. This provides additional
       information about the target's altitude during potentially observable
       periods and includes its own colorbar.

       This component can be disabled with ``show_target_altitude=False``.

    6. Colorbars and final formatting
       Add colorbars for the twilight background and target altitude colormap
       (when enabled), along with the remaining plot labels and formatting.

    Parameters
    ----------
    x_dates_1d : array-like
        One-dimensional array of observation dates. 

    y_times_1d : array-like
        One-dimensional array of local times of day.

    target_alt_2d : array-like
        Two-dimensional array of target altitudes, in degrees.

    sun_alt_2d : array-like
        Two-dimensional array of Sun altitudes, in degrees.

    observer : Observer
        Observer object containing the observing location and timezone.

    target : Target
        Target object containing information about the astronomical target.
        
    target_min_alt : float, default=25
        Minimum target altitude, in degrees, for the target visibility
        highlight and altitude colormap.

    sun_max_alt : float, default=-6
        Maximum Sun altitude, in degrees, for the nighttime highlight.

    include_twilight_bg : bool, default=True
        Whether to display the twilight background.

    highlight_night : bool, default=True
        Whether to highlight periods when the Sun is below ``sun_max_alt``.

    highlight_target_above_horizon : bool, default=True
        Whether to highlight periods when the target is above ``target_min_alt``.

    show_target_altitude : bool, default=True
        Whether to display the target altitude colormap and its colorbar.
        
    discrete_or_contour : {"discrete", "contour"}, default="contour"
        Whether to display the twilight background as discrete color regions
        or smooth contours.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The completed figure, which can be saved or displayed by the caller.

    Examples
    --------
    Set up the observer, target, and visibility data:

    >>> observer = src.get_observer(observatory_name="Winer")
    >>> target = src.get_target(JPL_horizons_name="499")
    >>> visibility_1d = src.calc_visibility(observer, target)
    >>> x_dates_1d, y_times_1d, target_alt_2d = src.reshape_altitude(
    ...     visibility_1d["datetime_jd"], observer, visibility_1d["target_alt"]
    ... )
    >>> _, _, sun_alt_2d = src.reshape_altitude(
    ...     visibility_1d["datetime_jd"], observer, visibility_1d["sun_alt"]
    ... )

    Create the visibility plot:

    >>> fig = src.plot_visibility(
    ...     x_dates_1d, y_times_1d, target_alt_2d, sun_alt_2d, observer, target
    ... )
    """

    # 1. Setup figure 

    # Create figure 
    fig, (ax_top, ax_bottom) = plt.subplots(
        2, 1,
        figsize=(12, 5),
        gridspec_kw={'hspace': 0}
    )

    # Put x-axis ticks/labels on opposite sides
    ax_top.xaxis.tick_top()
    ax_top.xaxis.set_label_position('top')
    ax_bottom.xaxis.tick_bottom()
    ax_bottom.xaxis.set_label_position('bottom')

    # Y axis label 
    ax_top.set_ylabel(f"Local time ({str(observer.timezone)})") 

    for ax in [ax_top, ax_bottom]: 

        # X-axis: Dates 
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %d\n%Y'))
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=8, maxticks=14))
        ax.set_xlabel("Date of observation") 

        # Y-axis: Local time  
        def time_formatter(x, pos):
            var = mdates.num2date(x, tz=pytz.timezone(str(observer.timezone)))
            hour = var.hour % 12
            if hour == 0:
                hour = 12
            suffix = "AM" if var.hour < 12 else "PM"
            return f"{hour} {suffix}"
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(time_formatter))
        ax.yaxis.set_major_locator(mdates.HourLocator(interval=2)) 
        ax.yaxis.set_minor_locator(mdates.HourLocator(interval=1)) 

    # If target has been disabled, remove it from plot title 
    if highlight_target_above_horizon or show_target_altitude: 
        target_title_str = f"\nTarget: {target['targetname'][0]}" 
    else: 
        target_title_str = "" 
    ax_top.set_title(f"Observer: {observer.name} ({observer.coord_str})" + target_title_str)
    
    # Initialize legend and colorbar lists 
    legend_elements = [] 
    colorbar_list = []

    # Force gridlines to appear above everything 
    for ax in [ax_top, ax_bottom]: 
        ax.grid(color="black", lw=0.5, alpha=0.5)
        ax.xaxis.set_zorder(7)
        ax.yaxis.set_zorder(7)

    # Visibility masks 
    sun_below_horizon = sun_alt_2d <= sun_max_alt
    target_above_horizon = target_alt_2d > target_min_alt 
    all_constraints_mask = sun_below_horizon & target_above_horizon 

    # Set xlim of top and bottom axes independently 
    ax_bottom.set_xlim(x_dates_1d[0]-pd.Timedelta(days=1), x_dates_1d[-1]-pd.Timedelta(days=1)) 
    ax_top.set_xlim(x_dates_1d[0], x_dates_1d[-1])
    y_start1 = y_times_1d[0].replace(hour=12, minute=0, second=0, microsecond=0)
    y_mid1 = y_times_1d[0].replace(hour=23, minute=59, second=59, microsecond=999_999)
    y_mid2 = y_times_1d[0].replace(hour=0, minute=0, second=0, microsecond=0)
    y_end2 = y_times_1d[0].replace(hour=12, minute=0, second=0, microsecond=0)
    ax_bottom.set_ylim(y_start1, y_mid1) 
    ax_top.set_ylim(y_mid2, y_end2) 



    # 2: Twilight levels (blue to yellow) 
    if include_twilight_bg: 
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

        if discrete_or_contour == "contour": 

            for ax in [ax_bottom, ax_top]: 
                twilight_levels_plot = ax.contourf(
                    x_dates_1d,
                    y_times_1d,
                    sun_alt_2d, 
                    levels=levels,
                    colors=colors, 
                )

        if discrete_or_contour == "discrete": 

            for ax in [ax_bottom, ax_top]: 
                twilight_levels_plot = ax.pcolormesh(
                    x_dates_1d,
                    y_times_1d,
                    sun_alt_2d,
                    cmap=mcolors.ListedColormap(colors),
                    norm=mcolors.BoundaryNorm(levels, len(colors)),
                    shading='nearest',
                )

        # Twilight levels color bar 
        colorbar_list.append(("twilight", twilight_levels_plot))



    # 3: Sun altitude threshold contour
    if highlight_night: 

        border_lw = 1   
        night_border_color = "navy" 
        interior_color = (*mcolors.to_rgba(night_border_color)[:3], 0.15)

        if discrete_or_contour == "contour": 

            for ax in [ax_bottom, ax_top]: 
                # Interior 
                levels = [-90, sun_max_alt] 
                ax.contourf(
                    x_dates_1d,
                    y_times_1d,
                    sun_alt_2d,  
                    levels=levels,
                    colors=[interior_color], 
                )

                # Border 
                ax.contour(
                    x_dates_1d,
                    y_times_1d,
                    sun_alt_2d,  
                    levels=levels,
                    colors=night_border_color, 
                    linewidths=border_lw, 
                    zorder=5, 
                    ls="solid"
                )

        if discrete_or_contour == "discrete": 

            for ax in [ax_bottom, ax_top]: 

                # Interior 
                ax.pcolormesh(
                    x_dates_1d,
                    y_times_1d,
                    sun_below_horizon,
                    shading='nearest',
                    cmap=mcolors.ListedColormap([
                        (0, 0, 0, 0), # transparent 
                        interior_color 
                    ]),
                    vmin=0,
                    vmax=1,
                )

                # Border 
                ax.contour(
                    x_dates_1d,
                    y_times_1d,
                    sun_below_horizon.astype(int),
                    levels=[0.5],
                    colors=night_border_color,
                    linewidths=border_lw,
                    zorder=5
                )

        # Create fake region that can be displayed in the legend 
        legend_elements.append(
            mpatches.Patch(
                facecolor=interior_color, 
                edgecolor=night_border_color,
                linewidth=border_lw,
                label=f"Sun <{sun_max_alt}°" 
            ) 
        ) 



    # 4: Target visibility binary (ignore sun, just show if the target is up or not)
    if highlight_target_above_horizon: 

        border_lw = 1  
        target_border_color = "black" 
        interior_color = (*mcolors.to_rgba(target_border_color)[:3], 0.25)

        if discrete_or_contour == "contour": 

            for ax in [ax_bottom, ax_top]: 

                # Interior 
                levels = [target_min_alt, 90] 
                ax.contourf(
                    x_dates_1d,
                    y_times_1d,
                    target_alt_2d,  
                    levels=levels,
                    colors=[interior_color], 
                )

                # Border 
                ax.contour(
                    x_dates_1d,
                    y_times_1d,
                    target_alt_2d,  
                    levels=levels,
                    colors=target_border_color, 
                    linewidths=border_lw, 
                    zorder=5, 
                )

        if discrete_or_contour == "discrete": 

            for ax in [ax_bottom, ax_top]: 
            
                # Interior 
                ax.pcolormesh(
                    x_dates_1d,
                    y_times_1d,
                    target_above_horizon,
                    shading='nearest',
                    cmap=mcolors.ListedColormap([
                        (0, 0, 0, 0), # transparent 
                        interior_color 
                    ]),
                    vmin=0,
                    vmax=1,
                )

                # Border 
                ax.contour(
                    x_dates_1d,
                    y_times_1d,
                    target_above_horizon.astype(int),
                    levels=[0.5],
                    colors=target_border_color,
                    linewidths=border_lw,
                    zorder=5
                )

        # Create fake region that can be displayed in the legend 
        legend_elements.append(
            mpatches.Patch(
                facecolor=interior_color, 
                edgecolor=target_border_color,
                linewidth=border_lw,
                label=f"Target >{target_min_alt}°"
            ) 
        ) 



    # 5: Target altitude colormap 

    if show_target_altitude: 

        # Mask values that should not be displayed
        Z = np.ma.masked_where(~all_constraints_mask, target_alt_2d)

        # Contour levels every n_spacing degrees 
        n_spacing = 5 # degrees 
        levels = np.arange(0, 90.001, n_spacing)

        if discrete_or_contour == "contour": 

            for ax in [ax_bottom, ax_top]: 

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

        if discrete_or_contour == "discrete":

            cmap_original = plt.get_cmap("nipy_spectral") 
            colors_discrete = cmap_original(
                (levels[:-1] + levels[1:]) / 2 / 90
            )
            cmap_discrete = mcolors.ListedColormap(colors_discrete) 
            norm_discrete = mcolors.BoundaryNorm(
                levels,
                cmap_discrete.N,
                clip=True,
            )

            for ax in [ax_bottom, ax_top]: 

                target_alt_plot = ax.pcolormesh(
                    x_dates_1d,
                    y_times_1d,
                    Z,
                    cmap=cmap_discrete,
                    norm=norm_discrete,
                    shading="nearest",
                    zorder=4,
                )
    
        # Target altitude colorbar 
        colorbar_list.append(("target", target_alt_plot)) 



    # 6: Setup color bars, legend, and return fig 

    if colorbar_list:

        # Get combined bounding box of the two axes
        pos_top = ax_top.get_position()
        pos_bottom = ax_bottom.get_position()

        x_right = pos_top.x1
        y_bottom = pos_bottom.y0
        y_top = pos_top.y1
        total_height = y_top - y_bottom

        for count, (name, mappable) in enumerate(colorbar_list):

            # Determine horizontal position of colorbar
            if count == 0:
                pad = 0.007
            else:
                pad = 0.09

            # Create colorbar axis spanning both subplots
            cax = fig.add_axes([
                x_right + pad,
                y_bottom,
                0.04,
                total_height
            ])

            # Set up Target Altitude colorbar
            if name == "target":
                target_cbar = fig.colorbar(mappable, cax=cax)
                target_cbar.ax.set_xlabel("Target \naltitude \n(deg)")
                target_cbar.ax.xaxis.set_label_position('bottom')

                if highlight_target_above_horizon:
                    target_cbar.ax.axhline(
                        target_min_alt,
                        color=target_border_color,
                        lw=1
                    )

            # Set up Twilight Levels colorbar
            elif name == "twilight":
                twilight_cbar = fig.colorbar(mappable, cax=cax)

                twilight_cbar.ax.text(0.5, -60, "Night", fontsize=10, ha="center", va="center")
                twilight_cbar.ax.text(0.5, -15, "Astro.", fontsize=10, ha="center", va="center")
                twilight_cbar.ax.text(0.5, -9, "Naut-\n-ical", fontsize=10, ha="center", va="center")
                twilight_cbar.ax.text(0.5, -3, "Civil", fontsize=10, ha="center", va="center")
                twilight_cbar.ax.text(0.5, 3, "Civil", fontsize=10, ha="center", va="center")
                twilight_cbar.ax.text(0.5, 9, "Naut-\n-ical", fontsize=10, ha="center", va="center")
                twilight_cbar.ax.text(0.5, 15, "Astro.", fontsize=10, ha="center", va="center")
                twilight_cbar.ax.text(0.5, 60, "Day", fontsize=10, ha="center", va="center")

                twilight_cbar.ax.set_xlabel("Sun \naltitude \n(deg)")
                twilight_cbar.ax.xaxis.set_label_position('bottom')

                if highlight_night:
                    twilight_cbar.ax.axhline(
                        sun_max_alt,
                        color=night_border_color,
                        lw=1
                    )
                    
    ax_top.legend(handles=legend_elements, loc='upper right').set_zorder(8)
    
    return fig, [ax_top, ax_bottom]  













