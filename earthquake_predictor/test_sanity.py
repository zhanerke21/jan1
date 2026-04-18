# SANITY CHECK: Формулы интенсивности
from etl.transform import estimate_intensity

print('=== SANITY CHECK: 3 сценария ===')
print()

print('Сценарий 1: Mw3.2 ночь Алматы')
m = estimate_intensity(3.2, 5.0, 'soft_clay')
print(f'  MMI на 5km: {m:.1f} (< 3 = нет жертв)')
print(f'  Ожидаемо: 0 жертв, 0 ущерба')

print()
print('Сценарий 2: Mw5.5 день Алматы')
m1 = estimate_intensity(5.5, 1.0, 'soft_clay')
m2 = estimate_intensity(5.5, 8.0, 'soft_clay')
print(f'  MMI Almaly (1km): {m1:.1f}')
print(f'  MMI Alatau (8km): {m2:.1f}')
print(f'  Ожидаемо: десятки жертв вблизи')

print()
print('Сценарий 3: Mw7.5 ночь Алматы')
m1 = estimate_intensity(7.5, 1.0, 'soft_clay')
m2 = estimate_intensity(7.5, 8.0, 'soft_clay')
m3 = estimate_intensity(7.5, 15.0, 'alluvial')
print(f'  MMI Almaly (1km): {m1:.1f}')
print(f'  MMI Alatau (8km): {m2:.1f}')
print(f'  MMI Nauryzbay (15km): {m3:.1f}')
print(f'  Ожидаемо: тысячи жертв')

print()
print('Физическая проверка:')
r1 = estimate_intensity(7.5,10,'alluvial') > estimate_intensity(5.5,10,'alluvial')
r2 = estimate_intensity(6.0,5,'alluvial') > estimate_intensity(6.0,20,'alluvial')
r3 = estimate_intensity(6.0,10,'soft_clay') > estimate_intensity(6.0,10,'rocky')
print(f'  MMI растёт с магнитудой: {r1}')
print(f'  MMI падает с расстоянием: {r2}')
print(f'  MMI выше на мягком грунте: {r3}')
print(f'  ВСЕ проверки: {r1 and r2 and r3}')
