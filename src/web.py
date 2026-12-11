#!/usr/bin/env python3
# -*- coding: utf-8 -*-

#    Copyright (C) 2021 Triantafyllis Nikolaos
#    Copyright (C) 2026 Velentzas Vasilis (Gisola-BaBoo modifications)

#    This file is part of Gisola-BaBoo, which is based on Gisola.

#    Gisola is free software: you can redistribute it and/or modify
#    it under the terms of the GNU General Public License as published by
#    the Free Software Foundation, either version 3 of the License, 
#    or any later version.

#    Gisola is distributed in the hope that it will be useful,
#    but WITHOUT ANY WARRANTY; without even the implied warranty of
#    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#    GNU General Public License for more details.

#    You should have received a copy of the GNU General Public License
#    along with Gisola.  If not, see <https://www.gnu.org/licenses/>.

import os, re, shutil, glob
from obspy import UTCDateTime, read_events
from obspy.geodetics.base import degrees2kilometers
from jinja2 import Template
import smtplib, ssl
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

# local lib
import config, event

def getYears(cfg):

    l=sorted([str(x) for x in os.listdir(cfg['WorkDir']) if not os.path.isfile(os.path.join(cfg['WorkDir'],x))], reverse=True)
    try:
        l.remove('all')
    except:
        pass

    return l + ['all']

def getList(cfg, year, all=False):
    mtlist=[]

    for folder in sorted(os.listdir(os.path.join(cfg['WorkDir'],str(year))), reverse=True):
        # if not dir, ignore it
        if os.path.isfile(os.path.join(cfg['WorkDir'],str(year),folder)):
            continue

        try:
            dirs=[x for x in glob.glob(os.path.join(cfg['WorkDir'],str(year),folder, '*')) if os.path.isfile(os.path.join(x,'output','event.xml'))]
            rundir=max(dirs, key=os.path.getctime)

            _summary_path = os.path.join(rundir, 'output', 'event_summary.json')
            if os.path.isfile(_summary_path):
                import json as _json
                s = _json.load(open(_summary_path))
                _status = s['evaluation_status']
                beachball = os.path.join(folder, os.path.basename(rundir), 'output', 'plots',
                                         'beachball.png' if _status == 'preliminary' else 'beachball.revise.png')
                atlas     = os.path.join(folder, os.path.basename(rundir), 'output', 'plots',
                                         'map.png' if _status == 'preliminary' else 'map.revise.png')
                index     = os.path.join(folder, os.path.basename(rundir), 'output', 'index.html')
                if all:
                    beachball = os.path.join('..', str(year), beachball)
                    atlas     = os.path.join('..', str(year), atlas)
                    index     = os.path.join('..', str(year), index)
                mtlist.append('{},{:.4f},{:.4f},{:d},{:.1f},{:.3e},{},{:d},{:d},{:d},{},{},{},{},{:.4f},{:.4f}\n'.format(
                    s['org_time'], s['org_latitude'], s['org_longitude'],
                    int(round(s['org_depth_m'] / 1000)), s['mag_mag'], s['scalar_moment'],
                    beachball, s['strike'], s['dip'], s['rake'],
                    atlas, s['quality'], index, _status,
                    s['hypo_latitude'], s['hypo_longitude']))
            else:
                # fallback: parse full event.xml (older events without summary)
                evt=read_events(os.path.join(rundir,'output','event.xml'))[0]
                fm=evt.preferred_focal_mechanism()
                horg=[_ for _ in evt.origins if _.resource_id==fm.triggering_origin_id][0]
                org=[_ for _ in evt.origins if _.resource_id==fm.moment_tensor.derived_origin_id][0]
                mag=[_ for _ in evt.magnitudes if _.origin_id==org.resource_id][0]
                beachball=os.path.join(folder,os.path.basename(rundir), 'output', 'plots', ('beachball.png' if org.evaluation_status=='preliminary' else 'beachball.revise.png'))
                atlas=os.path.join(folder,os.path.basename(rundir), 'output', 'plots', ('map.png' if org.evaluation_status=='preliminary' else 'map.revise.png'))
                index=os.path.join(folder,os.path.basename(rundir), 'output', 'index.html')
                if all:
                    beachball=os.path.join('..',str(year),beachball)
                    atlas=os.path.join('..',str(year),atlas)
                    index=os.path.join('..',str(year),index)
                mtlist.append('{},{:.4f},{:.4f},{:d},{:.1f},{:.3e},{},{:d},{:d},{:d},{},{},{},{},{:.4f},{:.4f}\n'.format(str(org.time).split('.')[0].replace('T', ' '), org.latitude, org.longitude, int(round(org.depth/1000)), mag.mag, fm.moment_tensor.scalar_moment, beachball, int(fm.nodal_planes.nodal_plane_1.strike), int(fm.nodal_planes.nodal_plane_1.dip), int(fm.nodal_planes.nodal_plane_1.rake), atlas, fm.moment_tensor.extra['quality'].value, index,org.evaluation_status,horg.latitude,horg.longitude))
        except:
            continue

    # write mtlist to file
    #with open(str(year), 'w') as f:
    #    f.write(''.join([mt for mt in mtlist]))
    mtlist.sort(reverse=True)
    return mtlist

def renderHome(year=None):

    # Read file content and create template object
    template = Template(open(os.path.join('web','templates','home.html'), 'r').read())

    years=getYears(config.cfg)

    if not year:
        org=event.getOrigin(config.cfg,config.evt,config.cfg['Watcher']['Historical'])
        year=str(org.time)[:4]

    mtlist=getList(config.cfg, year)

    # Render HTML Template String
    out = template.render(years=years, current=str(year), lines=mtlist, agency=config.cfg['Citation']['Agency'], website=config.cfg['Citation']['Website'], threshold=config.cfg['Citation']['Quality'], list='.?show=1')

    # output html year
    with open(os.path.join(config.cfg['WorkDir'],str(year), 'list_all.html'), 'w') as f:
        f.write(out)

    if config.cfg['Citation']['Logo']:
        shutil.copy(config.cfg['Citation']['Logo'], os.path.join(config.cfg['WorkDir'],str(year),'logo.png'))
 
    # Read file content and create template object
    template = Template(open(os.path.join('web','templates','map.html'), 'r').read())

    # Render HTML Template String
    out = template.render(years=years, current=str(year), lines=mtlist[::-1], agency=config.cfg['Citation']['Agency'], website=config.cfg['Citation']['Website'], threshold=config.cfg['Citation']['Quality'])

    # output html year
    with open(os.path.join(config.cfg['WorkDir'],str(year), 'index.html'), 'w') as f:
        f.write(out)

    # filter based on Quality Threshold
    qualities=['A1','A2','A3','A4','B1','B2','B3','B4','C1','C2','C3','C4','D1','D2','D3','D4']
    qualities=qualities[:qualities.index(config.cfg['Citation']['Quality'])+1]
    mtlist=list(filter(lambda x: (x.split(',')[11] in qualities), mtlist))

    # Read file content and create template object
    template = Template(open(os.path.join('web','templates','home.html'), 'r').read())

    # Render HTML Template String
    out = template.render(years=years, current=str(year), lines=mtlist, agency=config.cfg['Citation']['Agency'], website=config.cfg['Citation']['Website'], threshold=config.cfg['Citation']['Quality'], list='.')

    # output html year
    with open(os.path.join(config.cfg['WorkDir'],str(year), 'list.html'), 'w') as f:
        f.write(out)

    # create years file
    #with open(os.path.join(config.cfg['WorkDir'],'years'), 'w') as f:
    #    f.write(' '.join(years))


    # if given year is the current/latest year
    try:
        if year==years[0]:
            with open(os.path.join(config.cfg['WorkDir'], 'index.html'), 'w') as f:
                f.write("<html><head></head><script>window.location.href = '"+str(year)+"';</script><body></body></html>")
    except:
        pass

def commandRenderHome(cfg=None,year=None):

    # Read file content and create template object
    template = Template(open(os.path.join('web','templates','home.html'), 'r').read())

    years=getYears(cfg)

    if not year:
        org=event.getOrigin(config.cfg,config.evt,cfg['Watcher']['Historical'])
        year=str(org.time)[:4]

    if year=='all':
        mtlist=[]
        try:
            os.makedirs(os.path.join(cfg['WorkDir'],str(year)))
        except:
            pass
        for y in sorted(years, reverse=True)[1:]:
            mtlist+=getList(cfg, y, all=True)
    else:
        mtlist=getList(cfg, year)

    # Render HTML Template String
    out = template.render(years=years, current=str(year), lines=mtlist, agency=cfg['Citation']['Agency'], website=cfg['Citation']['Website'], threshold=cfg['Citation']['Quality'], list='.?show=1')

    # output html year
    with open(os.path.join(cfg['WorkDir'],str(year), 'list_all.html'), 'w') as f:
        f.write(out)

    if cfg['Citation']['Logo']:
        shutil.copy(cfg['Citation']['Logo'], os.path.join(cfg['WorkDir'],str(year),'logo.png'))

    # Read file content and create template object
    template = Template(open(os.path.join('web','templates','map.html'), 'r').read())

    # Render HTML Template String
    out = template.render(years=years, current=str(year), lines=mtlist[::-1], agency=cfg['Citation']['Agency'], website=cfg['Citation']['Website'], threshold=cfg['Citation']['Quality'])

    # output html year
    with open(os.path.join(cfg['WorkDir'],str(year),'index.html'), 'w') as f:
        f.write(out)

    # filter based on Quality Threshold
    qualities=['A1','A2','A3','A4','B1','B2','B3','B4','C1','C2','C3','C4','D1','D2','D3','D4']
    qualities=qualities[:qualities.index(cfg['Citation']['Quality'])+1]
    mtlist=list(filter(lambda x: (x.split(',')[11] in qualities), mtlist))

    # Read file content and create template object
    template = Template(open(os.path.join('web','templates','home.html'), 'r').read())

    # Render HTML Template String
    out = template.render(years=years, current=str(year), lines=mtlist, agency=cfg['Citation']['Agency'], website=cfg['Citation']['Website'], threshold=cfg['Citation']['Quality'], list='.')

    # output html year
    with open(os.path.join(cfg['WorkDir'], str(year), 'list.html'), 'w') as f:
        f.write(out)

    # create years file
    #with open(os.path.join(cfg['WorkDir'],'years'), 'w') as f:
    #    f.write(' '.join(years))

    # if given year is the current/latest year
    try:
        if year==years[0]:
            with open(os.path.join(cfg['WorkDir'], 'index.html'), 'w') as f:
                f.write("<html><head></head><script>window.location.href = '"+str(year)+"';</script><body></body></html>")
    except:
        pass

def _whole_percents(values):
    """Decomposition percentages as integers whose absolute values add up to 100
    (largest remainder rounding); the signs of CLVD and ISO are kept."""
    _total = sum(abs(v) for v in values)
    if not _total:
        return [0] * len(values)
    _exact = [abs(v) * 100.0 / _total for v in values]
    _whole = [int(v) for v in _exact]
    for i in sorted(range(len(values)), key=lambda i: _whole[i] - _exact[i])[:100 - sum(_whole)]:
        _whole[i] += 1
    return [-n if v < 0 else n for n, v in zip(_whole, values)]


def renderEvent():

    fm=event.getFocalMechanism(config.evt)
    # hypo
    org=[_ for _ in config.evt.origins if _.resource_id==fm.triggering_origin_id][0]
    mag=[_ for _ in config.evt.magnitudes if _.origin_id==org.resource_id][0]
    # mt
    org2=[_ for _ in config.evt.origins if _.resource_id==fm.moment_tensor.derived_origin_id][0]
    mag2=[_ for _ in config.evt.magnitudes if _.origin_id==org2.resource_id][0]

    # Inversion type of THIS solution, from its QuakeML: 'general' = full moment
    # tensor (ISO shown), 'zero trace' = deviatoric (ISO = N/A). Not a new geobox
    # check, which would use the centroid instead of the catalog location.
    _mt = fm.moment_tensor
    if _mt.inversion_type == 'general':
        inversion_type = 'Full MT'
        dc_value, clvd_value, iso_display_value = _whole_percents([_mt.double_couple, _mt.clvd, _mt.iso])
    else:
        inversion_type = 'Deviatoric MT'
        dc_value, clvd_value = _whole_percents([_mt.double_couple, _mt.clvd])
        iso_display_value = 'N/A'

    # Read file content and create template object
    template = Template(open(os.path.join('web','templates','index.html'), 'r').read())

    components=fm.extra.components.value

    stations=[]
    for i in range(1,len(components)+1,3):
        stations.append('{} {} {} {} {:d}'.format(
        components['component_'+str(i)]['attrib']['{custom}station'], 
        components['component_'+str(i)]['attrib']['{custom}variance'] if not components['component_'+str(i)]['attrib']['{custom}variance']=='None' else '-', 
        components['component_'+str(i+1)]['attrib']['{custom}variance'] if not components['component_'+str(i+1)]['attrib']['{custom}variance']=='None' else '-', 
        components['component_'+str(i+2)]['attrib']['{custom}variance'] if not components['component_'+str(i+2)]['attrib']['{custom}variance']=='None' else '-', 
        int(round(float(components['component_'+str(i)]['attrib']['{custom}distance']),0))))

    # Normalize frequencies to always be a 4-element repr string for the template.
    # allstat may have 2 values (fmin fmax) or 4 (f1 f2 f3 f4 trapezoidal).
    _frqs_raw = components['component_1']['attrib']['{custom}frequencies']
    _frqs_parts = [x for x in _frqs_raw[1:-1].replace("'", '').replace(' ', '').split(',') if x]
    if len(_frqs_parts) == 2:
        _frqs_parts = [_frqs_parts[0], _frqs_parts[0], _frqs_parts[1], _frqs_parts[1]]
    _frqs_str = str(_frqs_parts)[1:-1]   # e.g. "'0.05', '0.20', '0.05', '0.20'"
    # only fmin and fmax (repeated above): there is no taper to show
    _tapered = not (_frqs_parts[0] == _frqs_parts[1] and _frqs_parts[2] == _frqs_parts[3])

    # Render HTML Template String
    out = template.render(home=os.path.join('..','..','..'),
                          agency=config.cfg['Citation']['Agency'], 
                          logo=os.path.join('..','..','..','logo.png'),
                          website=config.cfg['Citation']['Website'],
                          quakeml='event.xml',
                          txt='mt.txt' if org2.evaluation_status=='preliminary' else 'mt.revise.txt',
                          logfile='log' if org2.evaluation_status=='preliminary' else 'log.revised',
                          emsc='emsc.txt' if org2.evaluation_status=='preliminary' else 'emsc.revise.txt',
                          beachball='plots/beachball.png' if org2.evaluation_status=='preliminary' else 'plots/beachball.revise.png',
                          atlas='plots/map.png' if org2.evaluation_status=='preliminary' else 'plots/map.revise.png',
                          misfit='plots/misfit.png' if org2.evaluation_status=='preliminary' else 'plots/misfit.revise.png',
                          streams='plots/streams.png' if org2.evaluation_status=='preliminary' else 'plots/streams.revise.png',
                          top='plots/top.png' if org2.evaluation_status=='preliminary' else 'plots/top.revise.png',
                          time='plots/time.png' if org2.evaluation_status=='preliminary' else 'plots/time.revise.png',
                          northeast='plots/northeast.png' if org2.evaluation_status=='preliminary' else 'plots/northeast.revise.png',
                          datetime=org2.time.strftime("%Y-%m-%d %H:%M:%S.%f")[:-4],
                          latitude='{:.4f}'.format(org2.latitude), 
                          longitude='{:.4f}'.format(org2.longitude),
                          depth='{:d}'.format(int(round(org2.depth/1000,0))),
                          cdepth='{:.1f}'.format(round(org2.depth/1000,1)),
                          mw='{:.1f}'.format(round(mag2.mag,1)),
                          mag_type='{}'.format(mag2.magnitude_type),
                          evt_id=os.path.basename(str(config.evt.resource_id)),
                          evt_mode=fm.evaluation_mode,
                          evt_status=fm.evaluation_status,
                          inversion_type=inversion_type,
                          corr='{:.2f}'.format(float(fm.moment_tensor.extra['correlation'].value)),
                          dc=dc_value,
                          min_sin='{:.3e}'.format(float(fm.moment_tensor.extra['min_singular'].value)),
                          max_sin='{:.3e}'.format(float(fm.moment_tensor.extra['max_singular'].value)),
                          var='{:.2f}'.format(fm.moment_tensor.variance),
                          clvd=clvd_value,
                          con_num='{:.2f}'.format(float(fm.moment_tensor.extra['condition_number'].value)),
                          quality=fm.moment_tensor.extra['quality'].value,
                          iso=iso_display_value,
                          stvar='{:.2f}'.format(float(fm.moment_tensor.extra['stvar'].value)),
                          fmvar='{:.2f}'.format(float(fm.moment_tensor.extra['fmvar'].value)),
                          hdatetime=org.time.strftime("%Y-%m-%d %H:%M:%S.%f")[:-4],
                          hlatitude='{:.4f}'.format(org.latitude), 
                          hlongitude='{:.4f}'.format(org.longitude),
                          hdepth='{:.1f}'.format(round(org.depth/1000,1)),
                          hmag='{:.1f}'.format(mag.mag),
                          hmag_type='{}'.format(mag.magnitude_type),
                          sta_count=org2.quality.used_station_count,
                          azm_gap='{:.2f}'.format(org2.quality.azimuthal_gap),
                          min_dist='{:.1f}'.format(degrees2kilometers(org2.quality.minimum_distance)),
                          max_dist='{:.1f}'.format(degrees2kilometers(org2.quality.maximum_distance)),
                          stations=stations,
                          frqs=_frqs_str,
                          tapered=_tapered,
                          nodals=fm.nodal_planes,
                          axes=fm.principal_axes,
                          mrr='{:.3e}'.format(fm.moment_tensor.tensor.m_rr),
                          mtt='{:.3e}'.format(fm.moment_tensor.tensor.m_tt),
                          mpp='{:.3e}'.format(fm.moment_tensor.tensor.m_pp),
                          mrt='{:.3e}'.format(fm.moment_tensor.tensor.m_rt),
                          mrp='{:.3e}'.format(fm.moment_tensor.tensor.m_rp),
                          mtp='{:.3e}'.format(fm.moment_tensor.tensor.m_tp),
                          mo='{:.3e}'.format(fm.moment_tensor.scalar_moment),)

    # output html year
    with open(os.path.join(config.outputdir, 'index.html'), 'w') as f:
        f.write(out)

MAP_ICON = 'https://raw.githubusercontent.com/VasilisVel/Gisola-BaBoo/main/src/web/templates/map.png'
REPO = 'https://github.com/VasilisVel/Gisola-BaBoo'


def _email_results(fm):
    """Solution summary of the e-mail: the best solution and, if the bootstrap ran, the ensemble statistics."""
    _p1, _p2 = fm.nodal_planes.nodal_plane_1, fm.nodal_planes.nodal_plane_2
    _style = "font-family:'Montserrat',sans-serif;font-size:14px;color:#333333;"
    _cell = 'padding:3px 12px;text-align:center;'
    _rows = ''
    _file = os.path.join(config.outputdir, 'bootstrap_results.revise.dat' if config.revise else 'bootstrap_results.dat')
    if os.path.exists(_file):
        with open(_file, encoding='utf-8') as _:
            for _line in _:
                _m = re.match(r'^(M0|Mw|DC|CLVD|ISO)\b[^:]*:\s*(\S+)\s+68%:\s*\[(.+?)\]\s+95%:\s*\[(.+?)\]', _line)
                if _m:
                    _rows += '<tr><td style="{0}text-align:left;font-weight:bold;">{1}</td><td style="{0}">{2}</td><td style="{0}">{3}</td><td style="{0}">{4}</td></tr>'.format(
                        _cell, _line.split(':')[0].strip(), *_m.groups()[1:])
    _table = ''
    if _rows:
        _table = '<table style="margin:20px auto 0 auto;border-collapse:collapse;{}"><tr><th></th><th style="{}">Mean</th><th style="{}">68% interval</th><th style="{}">95% interval</th></tr>{}</table>'.format(
            _style, _cell, _cell, _cell, _rows)
    return _table + '<p style="text-align:center;{}">Best solution: VR {:.0f}% | NP1 {:.0f}/{:.0f}/{:.0f} | NP2 {:.0f}/{:.0f}/{:.0f} (strike/dip/rake)</p>'.format(
        _style, fm.moment_tensor.variance_reduction, _p1.strike, _p1.dip, _p1.rake, _p2.strike, _p2.dip, _p2.rake)


def _email_html(fm, subject):
    _page = os.path.join(config.cfg['Notification']['Email']['HostSite'], os.path.relpath(config.outputdir, config.cfg['WorkDir']))
    _home = os.path.dirname(os.path.dirname(os.path.dirname(_page)))
    return """<html><body>
<h4 style="margin: 0px; color: #000000; line-height: 140%; text-align: center; word-wrap: break-word; font-weight: normal; font-family: 'Montserrat',sans-serif; font-size: 22px;">{subject}<br><br>
<a href="{home}" target="_self" style="display: inline-block; padding: 0px 20px; text-decoration: none; color: #3AAEE0; font-size: 12px; line-height: 16.8px; vertical-align: middle;"><img src="{icon}" alt="Map" title="Map" width="32"><br>Map</a>
<a href="{page}" target="_self" style="box-sizing: border-box; display: inline-block; font-family: 'Montserrat',sans-serif; text-decoration: none; text-align: center; color: #FFFFFF; background-color: #3AAEE0; border-radius: 4px; padding: 10px 20px; font-size: 14px; line-height: 16.8px; vertical-align: middle;">More Info</a></h4>
{results}
<table style="font-family:'Montserrat',sans-serif;" role="presentation" cellpadding="0" cellspacing="0" width="100%" border="0"><tbody><tr><td style="padding:20px;" align="left">
<div style="color: #7d7d7d; line-height: 140%; text-align: center; word-wrap: break-word;"><p style="font-size: 14px; line-height: 140%;"><span style="font-size: 12px; line-height: 16.8px;">&#127215; {year} Gisola-BaBoo - More info <a href="{repo}" target="_self">{repo}</a></span></p></div>
</td></tr></tbody></table></body></html>""".format(subject=subject, home=_home, page=_page, icon=MAP_ICON, results=_email_results(fm), year=UTCDateTime().now().year, repo=REPO)


def email():

    if not config.cfg['Notification']['Email']['Smtp']:
        return 

    fm=config.evt.preferred_focal_mechanism()
    # mt
    org2=[_ for _ in config.evt.origins if _.resource_id==fm.moment_tensor.derived_origin_id][0]
    mag2=[_ for _ in config.evt.magnitudes if _.origin_id==org2.resource_id][0]

    msg=MIMEMultipart("alternative")
    msg["From"] = config.cfg['Notification']['Email']['Sender']
    msg["Subject"] = '{} || {} {} || {}, {} || {} km || {} || {}'.format( \
                 org2.time.strftime("%Y-%m-%d %H:%M:%S.%f")[:-4], \
                 '{:.1f}'.format(round(mag2.mag,1)), \
                 '{}'.format(mag2.magnitude_type), \
                 '{:.4f}'.format(org2.latitude), \
                 '{:.4f}'.format(org2.longitude), \
                 '{:d}'.format(int(round(org2.depth/1000,0))),\
                  fm.moment_tensor.extra['quality'].value, \
                  'Gisola-BaBoo')



    html = _email_html(fm, msg["Subject"])

    # Turn these into plain/html MIMEText objects
    # Add HTML/plain-text parts to MIMEMultipart message
    # The email client will try to render the last part first
    msg.attach(MIMEText(html, "html"))

    with smtplib.SMTP(config.cfg['Notification']['Email']['Smtp'].split(':')[0], config.cfg['Notification']['Email']['Smtp'].split(':')[1]) as server:
        server.ehlo()  # Can be omitted
        server.starttls(context=ssl.create_default_context())
        server.ehlo()  # Can be omitted
        server.login(config.cfg['Notification']['Email']['User'], config.cfg['Notification']['Email']['Pass'])
        for recipient in config.cfg['Notification']['Email']['Recipients'].replace(', ', ',').split(','):
            # Delete the "To" header if it exists from previous iteration
            if "To" in msg:
                del msg["To"]
            msg["To"] = recipient
            server.sendmail(config.cfg['Notification']['Email']['Sender'], recipient, msg.as_string())
        server.quit()
