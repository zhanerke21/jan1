import traceback
try:
    from ml.inference import InferenceEngine
    from etl.transform import transform_event_district
    from database.database import Database

    db = Database()
    districts = db.get_all_districts()
    eq = {
        'event_id': 'test_mw75',
        'latitude': 43.25, 'longitude': 76.92,
        'magnitude': 7.5, 'depth_km': 10
    }

    eng = InferenceEngine()
    loaded = eng.load_models()
    print(f'Models loaded: {loaded}')
    print(f'Classifier: {eng.models.fatalities_classifier is not None}')
    print(f'FatalReg: {eng.models.fatalities_regressor is not None}')
    print(f'EconReg: {eng.models.economic_loss_regressor is not None}')
    print(f'BldReg: {eng.models.buildings_regressor is not None}')

    feats = []
    for d in districts:
        ft = transform_event_district(eq, d)
        if ft:
            ft['district_name'] = d.get('district_name', '')
            ft['city_name'] = 'Almaty'
            feats.append(ft)

    feats.sort(key=lambda x: x['estimated_intensity'], reverse=True)
    print(f'\n{len(feats)} районов:')
    for ft in feats[:3]:
        print(f"  {ft['district_name']} MMI={ft['estimated_intensity']:.1f} dist={ft['distance_to_epicenter_km']:.1f}km pop={ft['population_total']:,} vuln={ft['vulnerability_score']:.2f}")

    print('\nML Predictions:')
    preds = eng.predict(feats)
    for p in preds[:3]:
        print(f"  {p['district_name']} fatal={p['est_fatalities']} 95ci={p.get('est_fatalities_95ci')} sources={p.get('data_sources_used',[])}")

    # Sanity checks
    print('\nSanity checks:')
    print(f'  7 районов: {len(preds) == 7}')
    print(f'  Все >= 0: {all(p["est_fatalities"] >= 0 for p in preds)}')
    print(f'  Сортировка: {preds[0]["est_fatalities"] >= preds[-1]["est_fatalities"]}')
    print(f'  data_sources_used: {preds[0].get("data_sources_used",[])}')

except Exception as e:
    traceback.print_exc()
