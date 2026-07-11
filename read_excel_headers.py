import pandas as pd

try:
    print("Production Data Columns:")
    prod_df = pd.read_excel('_h_batch_production_data.xlsx')
    print(prod_df.columns.tolist())
    
    print("\nProcess Telemetry Summary Columns:")
    summary_df = pd.read_excel('_h_batch_process_data.xlsx', sheet_name='Summary')
    print(summary_df.columns.tolist())
    
    print("\nFirst Batch Telemetry Columns:")
    sheet_names = pd.ExcelFile('_h_batch_process_data.xlsx').sheet_names
    if len(sheet_names) > 1:
        first_batch = sheet_names[1] if sheet_names[0] == 'Summary' else sheet_names[0]
        batch_df = pd.read_excel('_h_batch_process_data.xlsx', sheet_name=first_batch)
        print(batch_df.columns.tolist())

except Exception as e:
    print("Error reading excel files:", e)
