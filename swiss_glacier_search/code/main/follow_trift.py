import sys, os; S="/data/glacier_work"; sys.path[:0]=[S+"/tools",S+"/search"]
os.environ.setdefault("FINDER_SITES", S+"/search/sites_all.json"); os.environ.setdefault("FINDER_LIMIT_GB","25"); sys.dont_write_bytecode=True
if __name__=="__main__":
    import cv2; cv2.setNumThreads(1)
    from finder import follow, sheet
    import pandas as pd
    E,N=2670613.13,1169590.04; Y=[2010,2013,2016,2018,2021,2024]
    t=follow(E,N,Y,radius=3,mode="rock",colour="yellow",ref_year=2024); t.to_pickle(S+"/search/look/trift_follow.pkl")
    pd.set_option("display.width",250,"display.max_columns",60,"display.max_colwidth",160)
    print(t.columns.tolist()); c=[x for x in ("year","E","N","length_m","width_m","thin","azimuth","hue","chroma","L","contrast","likeness","moved","move_m","coord_m","by_chance","rate_km2","same_as") if x in t]; print(t[c].round(2).to_string(index=False))
    for r in t.itertuples(): print(r.year,"|",getattr(r,"why",""))
    sheet(E,N,Y,S+"/search/look/trift_sheet.jpg",table=t,size_m=8,brighten=True)
