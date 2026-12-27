from download import download,base
urls={
2022:'and-class-information/investment_company_series_class_2022.csv',
2023:'class-information/investment_company_series_class_2023.csv',
2024:'and-class-information/investment-company-series-class-2024.csv',
2025:'class-information/investment-company-series-class-2025.csv',
2026:'class-information/investment-company-series-class-2026.csv'}
if __name__=='__main__':
    for year in [2022,2024,2025,2023,2026]:
        url='https://www.sec.gov/files/investment/data/other/investment-company-series-'+urls[year]
        download(url,base/f'{year}.csv')
        print((base/f'{year}.csv').open('rb').readline()[:500],flush=True)
