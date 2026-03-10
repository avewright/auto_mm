"""Explore Massey ordinals data."""
import pandas as pd

mo = pd.read_csv('data/MMasseyOrdinals.csv')
print(f'Shape: {mo.shape}')
print(f'Columns: {list(mo.columns)}')
print(f'Seasons: {mo.Season.min()}-{mo.Season.max()}')
print(f'Systems: {mo.SystemName.nunique()} unique')
print(f'DayNum range: {mo.RankingDayNum.min()}-{mo.RankingDayNum.max()}')
print(f'\nTop systems by season coverage:')
top = mo.groupby("SystemName")["Season"].nunique().sort_values(ascending=False).head(20)
for name, count in top.items():
    print(f'  {name}: {count} seasons')

# Check which have final pre-tourney rankings (DayNum 128-133)
final = mo[(mo.RankingDayNum >= 128) & (mo.RankingDayNum <= 133)]
print(f'\nFinal pre-tourney rankings (Day 128-133): {len(final)} entries')
top_final = final.groupby("SystemName")["Season"].nunique().sort_values(ascending=False).head(20)
print('Top systems with final rankings:')
for name, count in top_final.items():
    print(f'  {name}: {count} seasons')

# Check ordinal values
print(f'\nOrdinalRank range: {mo.OrdinalRank.min()}-{mo.OrdinalRank.max()}')

# Check specific well-known systems
for sys_name in ['POM', 'SAG', 'MOR', 'KPK', 'DOL', 'RTH', 'COL', 'AP', 'WOL', 'RPI']:
    subset = mo[mo.SystemName == sys_name]
    if len(subset) > 0:
        seasons = subset.Season.nunique()
        print(f'  {sys_name}: {seasons} seasons, rank range {subset.OrdinalRank.min()}-{subset.OrdinalRank.max()}')
