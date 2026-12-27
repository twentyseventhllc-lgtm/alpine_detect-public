RED OBJECT ON THE GLACIER "OBERS ISCHMEER" (Grindelwald, canton Bern), Swiss coordinates LV95 (E, N in metres). All photos are open data of swisstopo.
Places measured so far (please measure again yourself, +-0.2 m):
  2022-07-13 10:22 UTC  kry-2022-07-13t1022  2650209.1 / 1159008.3
  2023-08-20 09:02 UTC  kry-2023-08-20t0902  2650188.7 / 1159073.3
  2024-08-22 09:24 UTC  kry-2024-08-22t0924  2650174.7 / 1159123.4      also on the countrywide photo of 2024 (only the year is known, 25 cm): 2650175.0 / 1159123.4
  2025-09-18 10:31 UTC  kry-2025-09-18t1031  2650162.8 / 1159163.6      (with infrared, 16 bit, bands NIR,R,G,B)
Glacier flights have 10 cm pixels. No glacier flight before 2022 shows the place; countrywide photos (25 cm, delivered as 10 cm) exist for 2018, 2021, 2024. Place about 2,290 to 2,350 m high. Hut Schreckhornhuette SAC (2,529 m) is within about 1.5 km.
Pictures: isch_a.jpg (2025 above, 2024 below), isch_b.jpg (2023), isch_d.jpg (2022 above, 2023 below), sl.jpg (countrywide 2024 above, 2021 below).
PROGRAMS (Python: S/venv/bin/python -W ignore, S = ; run them from this folder, write your own files only into your own subfolder A, B or C):
  trail.py OUT.jpg SIZE "flight,E,N" "flight,E,N" ...    same thing at different places on different flights (natural, strong colours, infrared/red+green), SIZE in metres
  near.py E N OUT.jpg SIZE id1,id2                         very near views of one place on the named flights
  wide.py E N OUT.jpg flight 12 60 300                     several window sizes side by side (Python for this one: S/cenv/bin/python)
  place.py E N OUT.jpg SIZE Y0 Y1                          one place on all flights of the years Y0 to Y1
  redfind.py E N RADIUS Y0 Y1 [OUT.jpg]                    red and blue things round a place on all flights of these years
  group.py HALF OUT.jpg "flight,E,N" ...                   coloured things round the object in the frame that moves with it
  stdlook.py YEAR E N HALF OUT.jpg [PX]                    countrywide photo (2018, 2021, 2024): natural and strong colours, reddest lit places
  flow21.py                                                ice movement between the photos (uses flow21.pkl: brightness pictures 2021 to 2025 of the box 2650000-2650420 / 1158700-1159320, 0.25 m)
  S/search/motion.py track()                               pattern matching for ice movement;  S/search/own/ice_back.py NAME E N FLIGHT vE vN   follows a piece of ice through the years
  S/search/place.py (python -I, sys.path[:0]=[S+"/search"]): place.height(E,N), place.attributes("ch.swisstopo.swissnames3d",E,N,tol_m=700)
  S/search/kry_all.json = list of all glacier flights (id, rgb, nrgb, dsm links, geometry); S/search/net/model/fastread.py read(url,E0,N0,E1,N1,conns=4) -> dict img, valid, res, E0, N1
KNOWN THINGS FOR COMPARISON: parachute of a weather balloon (almost certain) on the Unteraargletscher 2656000.07/1159405.15 on kry-2024-08-22 (find the flight that shows it with place.py); red pieces (gear or clothing, unexplained) on the Breithorn glacier 2624977.0/1089825.3, 2625053.0/1089902.3 on kry-2025-09-06; living person in a red jacket 2656346.2/1156540.9 on kry-2023-08-22t0911; painted orange mark on rock 2620635.0/1110752.5 (2025).
Weather balloons (archive of the Payerne launches since 31 July 2021): the nearest landing before July 2022 was 5.5 km away; an ozone sonde (red parachute) came down about 0.7 km west of the place on 15 Nov 2024 (estimated 2649508/1159090), long after the object was first seen.
