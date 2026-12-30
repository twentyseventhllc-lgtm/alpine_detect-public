"""Writes cases/cases.csv: one row per missing person or group. No names: they are only in private/. Places are LV95."""
import csv, json
from pathlib import Path
H = Path(__file__).parent
C = "id,use,missing_since,people,place,last_known_point,E,N,plus_minus_m,route,clothing_colours,found_so_far,source_kind,grade".split(",")
nf = "not found"
R = [
("T_ALE1926", "target", "1926-03-04", 4, "Grosser Aletschfirn", "left the Loetschenluecke hut for Konkordia in the afternoon", 2640051, 1147241, 200, "down the Grosser Aletschfirn towards Konkordiaplatz; storm for three days; rucksacks probably left at the hut", "black leather purse (found); clothes: not found", "three found 27 June 2012 at E2648218 N1146353 (GPS 10 m); one still missing", "scientific paper; newspaper of 1926 (search summary); museum", "B"),
("T_COR1974", "target", "1974-12-31", 2, "Grand Combin / Glacier de Corbassiere", "signature in the Panossiere hut book (year of the entry not fully certain)", 2589240, 1094140, 3000, "not written in the hut book; car left at Liddes, on the other side of the mountain", nf, "one found 5 Sept 2022 (place not published); one still missing", "police; press (search summary)", "C"),
("T_MOR1963", "target", "1963-08-30", 1, "Vadret da Morteratsch", "seen above the Labyrinth at 3200 m", 2791300, 1139950, 200, "Boval hut to Marco e Rosa hut, on ski", nf, "parts found 2014 and 2015, 3.5 km from the place of loss; which parts: not published", "police", "A"),
("T_BRE2001", "target", "2001-08-24", 1, "Breithorn / Theodul glacier", "seen leaving the Theodul hut", 2620930, 1088060, 50, "Breithorn; the normal way is assumed", nf, "nothing", "police notice", "B"),
("T_BRE2017", "target", "2017-07-08", 1, "Breithorn, ridge between the summits", "place of the last call fixed by rescuers, not published; 30 m of cornice broken off beside it", 2624300, 1087640, 400, "traverse of the ridge", nf, "nothing", "press (search summary)", "A"),
("T_ROT2013", "target", "2013-07-27", 2, "Jungfrau, Rottalsattel", "ice axe at the Rottalsattel", 2640395, 1153700, 100, "normal way, descent", nf, "one ice axe", "press (search summary)", "A"),
("T_ROT2006a", "target", "2006-07-24", 2, "Jungfrau, Rottalsattel", "near the Rottalsattel on the descent", 2640395, 1153700, 300, "normal way, descent", nf, "a jacket and a rucksack at the time", "press (search summary)", "A"),
("T_ROT2006b", "target", "2006-07-24", 1, "Jungfrau, Innerer Rottalgrat", "supposed fall between the 2nd and 3rd fixed rope", 2639700, 1153750, 250, "Rottal hut to the Jungfrau", nf, "some things at the time", "climbers' website; press (search summary)", "B"),
("T_WEI1958", "target", "1958-07-21", 2, "Weisshorn north face / Bis glacier", "fell more than 1000 m to the glacier", 2622000, 1106100, 700, "Weisshorn", nf, "nothing", "press (search summary)", "B"),
("T_PIG2014", "target", "2014-04-18", 2, "Pigne d'Arolla", "near the summit; phone area known to the rescuers, not published", 2601285, 1093314, 1500, "Arolla, summit, Vignettes hut, on ski, in fog", nf, "nothing", "police", "C"),
("T_KMH2018", "target", "2018-04-07", 1, "Klein Matterhorn", "camera of the top station 09:10", 2622613, 1087578, 20, "unknown, on ski; place of loss within about 5 km", "thin race suit and wind jacket, colours not found", "nothing", "press (search summary)", "C"),
("T_BER2011", "target", "2011-04-28 (year calculated)", 1, "Piz Bernina / upper Morteratsch glacier", "tracks ended above the Gurgel", 2790350, 1139850, 300, "Gurgel and east ridge", "red trousers, orange jacket, blue helmet", "nothing known; may have been found since", "press", "B"),
("T_MAT1976", "target", "1976-08-27", 5, "Matterhorn", "just below the summit", 2617045, 1091675, 1500, "bivouac or descent in a snowstorm", nf, "nothing", "press; club bulletin (search summary)", "C"),
("T_DEB2025", "target", "2025-07-13", 1, "Dent Blanche, west face", "fell from the ridge at about 4200 m", 2613350, 1097820, 150, "descent by the south ridge", nf, "nothing (the second person was found)", "police", "A"),
("P01", "test", "1970-08", 2, "Matterhorn north face", "about 4200 m on the north face", 2616950, 1091750, 200, "north face", nf, "found 2014", "police; press", "A"),
("P02", "test", "1979-12", 1, "Matterhorn, Hoernli ridge", "fell about 20 m from the Solvay hut", 2617600, 1091900, 100, "Hoernli ridge", nf, "found 2013", "police; press", "A"),
("P03", "test", "1942-08-15", 2, "Glacier de Tsanfleuron", "met on the glacier at 16:30, fog at 17:00", "", "", "", "Saviese to an alp in the canton of Bern", nf, "found 2017", "police; press", "B"),
("P04", "test", "1987-08-11", 1, "Lagginhorn area", nf, "", "", "", nf, nf, "found 2017", "police; press", "C"),
("P05", "test", "1990-08", 1, "between Chamonix and Domodossola", "phone call on 1 August, place not found", "", "", "", "on foot over the Valais Alps", nf, "found 2022", "police; press", "D"),
("P06", "test", "1971-07", 1, "region of Saas-Fee", nf, "", "", "", nf, nf, "found 2022", "police; press", "C"),
("P08", "test", "1986-09", 1, "region of Zermatt", nf, "", "", "", nf, nf, "found 2023", "police; press", "C"),
("P09", "test", "1994-11-04", 2, "Obergabelhorn", nf, "", "", "", nf, nf, "one found 2000, one 2025", "police", "C"),
("P10", "test", "1992-09-04", 2, "mountains above Saas-Grund", "rucksack found January 1993", "", "", "", nf, nf, "found July 2026", "police; press", "B"),
("P11", "test", "2019-03-28", 1, "Klein Matterhorn / Plateau Rosa", "seen about 09:15 at the Plateau Rosa lift", 2620872, 1087064, 50, "on ski", nf, "found 2023", "police; press", "B"),
("WEN1974", "test", "1974-02", 1, "Titlis", nf, "", "", "", nf, nf, "found 2014", "police; press", "C"),
("STE2004", "test", "2004-10-25", 1, "Sustenhorn region", nf, "", "", "", nf, nf, "found 2023", "police; press", "C"),
("HUF1929", "test", "1929 (only a press theory that this is the find of 2026)", 1, "Schaerhorn", "seen on the way to the Chammliluecke", 2706950, 1187600, 500, "Schaerhorn", nf, "unknown person found August 2026", "press", "B"),
("GAU1946", "test (aircraft)", "1946-11-19", 0, "Gauligletscher", "crash place from an air photo", 2654205, 1163848, 150, "", "aluminium", "parts found 2012 to 2018; nobody missing", "scientific paper", "A"),
("JFF1968", "test (aircraft)", "1968-06-30", 0, "Jungfraufirn", "crash place in the accident report", 2641800, 1154800, 150, "", "", "wreck found 2022; nobody missing", "accident report; police", "A"),
("CLA1963", "test (aircraft)", "1963-05", 0, "Claridenfirn", "two damaged aircraft; which one was found is not settled", 2710000, 1187100, 1000, "", "", "found; nobody missing", "press", "B"),
("L01", "listed", "1865-07-14", 1, "Matterhorn, north face", "below the summit", 2617000, 1091800, 300, "descent", nf, "nothing sure", "books, press", "A"),
("L02", "listed", "1952-03-07", 8, "Guggigletscher (aircraft C-47)", "crash below the Moench", "", "", "", "", "aluminium", "unclear how many were recovered", "press", "C"),
("L03", "listed", "1954-04", 2, "Matterhorn, Hoernli side", "things left in the Hoernli hut", "", "", "", "Hoernli ridge", nf, "nothing", "press (search summary)", "C"),
("L04", "listed", "1981-04", 1, "Grand Combin", "ice avalanche; side of the mountain not certain", "", "", "", "ski", nf, "nothing; two others recovered", "press (search summary)", "C"),
("L05", "listed", "2000-01-15", 2, "car at Taesch", nf, "", "", "", nf, nf, "nothing", "police notice", "D"),
("L06", "listed", "2010-07-25", 1, "Jungfrau", nf, "", "", "", nf, nf, "unclear", "press", "D"),
("L07", "listed", "2017-08-23", 8, "Piz Cengalo, Val Bondasca", "rock avalanche", "", "", "", "", nf, "nothing", "press", "A, but under rock"),
("L08", "listed", "2017-08-30", 1, "Matterhorn, Lion ridge", nf, "", "", "", "Lion ridge", nf, "unclear", "press", "C, mostly Italy"),
("L09", "listed", "2021-07-22", 1, "Ferpecle / Val d'Herens", nf, "", "", "", nf, "unknown to the police too", "nothing", "police notice", "D"),
("L10", "listed", "2023-07-21", 2, "Monte Rosa, Lisjoch to Signalkuppe", "last seen at the Gnifetti hut", "", "", 1500, "way to the Margherita hut, partly over the Swiss Grenzgletscher", nf, "nothing", "press (search summary)", "B"),
("L11", "listed", "2023-03-31", 1, "Monte Rosa, south side", "phone near the Gnifetti hut", "", "", 2500, nf, nf, "nothing", "press (search summary)", "C, mostly Italy"),
("L12", "listed", "2026-07-31", 1, "Matterhorn, west face", nf, "", "", "", nf, "jacket already found", "nothing else", "press", "B"),
("L13", "listed", "2026-09-01", 1, "Matterhorn, Lion ridge", nf, "", "", "", nf, "white jacket", "nothing", "press", "C, mostly Italy"),
("L14", "listed", "about 1900 to today", "30 to 40", "Bernina massif", "number given by the police in 2013 and 2016", "", "", "", "", nf, "", "police", "D"),
("L15", "listed", "about 1900 to today", "24 to 28", "Matterhorn, all sides", "number given in the press", "", "", "", "", nf, "", "press", "D"),
]
if __name__ == "__main__":
    with open(H / "cases.csv", "w", newline="") as f: w = csv.writer(f); w.writerow(C); w.writerows(R)
    print(len(R), "rows;", sum(r[1] == "target" for r in R), "targets;", sum(r[1].startswith("test") for r in R), "past finds")
