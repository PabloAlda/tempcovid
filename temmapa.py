import os
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt


FILEPATH = r"ERA5_LAND_2mT_TMax_dailyvalue_EU_2022-10.nc"  
def main():
    if not os.path.exists(FILEPATH):
        raise FileNotFoundError(
            f"No encuentro el archivo:\n  {FILEPATH}\n"
            "Solución: pon el .nc en la misma carpeta que este .py o actualiza FILEPATH."
        )

    # 1) Abrir dataset
    ds = xr.open_dataset(FILEPATH)

    # 2) Comprobar variable
    if "t2m" not in ds.data_vars:
        raise KeyError(f"En el NetCDF no existe la variable 't2m'. Variables: {list(ds.data_vars)}")

    t2m = ds["t2m"]

    # 3) Seleccionar días 5 y 6 de octubre 2022
    t_2dias = t2m.sel(time=slice("2022-10-05", "2022-10-06"))

    # 4) Convertir a ºC (ERA5 suele venir en Kelvin)
    t_2dias_c = t_2dias - 273.15

    # 5) Promedio temporal de esos 2 días (campo 2D lat-lon)
    tmean_2dias_c = t_2dias_c.mean(dim="time")

    # (a) Temperatura máxima promediada (máximo del campo promedio 2 días)
    tmax_prom = float(tmean_2dias_c.max().values)

    # Sacar coordenadas donde ocurre el máximo (primer punto si hay empate)
    idx = np.unravel_index(np.nanargmax(tmean_2dias_c.values), tmean_2dias_c.shape)
    lat_max = float(tmean_2dias_c["latitude"].values[idx[0]])
    lon_max = float(tmean_2dias_c["longitude"].values[idx[1]])

    print("RESULTADO (a)")
    print(f"Temperatura máxima del campo promediado (5-6 Oct 2022): {tmax_prom:.2f} °C")
    print(f"Ocurre aprox. en: lat = {lat_max:.2f}, lon = {lon_max:.2f}")
    print()

    # (b) Mapa del área entre 4 y 22 ºC (usando el promedio de 2 días)
    mask = (tmean_2dias_c >= 4.0) & (tmean_2dias_c <= 22.0)

    # Convertimos a 0/1 para pintar fácil
    mask01 = mask.astype(np.int8)

    # Plot simple (sin cartopy): lon/lat y máscara
    plt.figure(figsize=(10, 6))
    plt.pcolormesh(
        ds["longitude"].values,
        ds["latitude"].values,
        mask01.values,
        shading="auto",
    )
    plt.xlabel("Longitud (°)")
    plt.ylabel("Latitud (°)")
    plt.title("Área con T (promedio 5–6 Oct 2022) entre 4 y 22 °C")
    cbar = plt.colorbar()
    cbar.set_label("1 = cumple (4–22 °C), 0 = no cumple")

    out_png = "mapa_area_4a22C_5y6Oct2022.png"
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.show()

    print("RESULTADO (b)")
    print(f"Mapa guardado como: {out_png}")


if __name__ == "__main__":
    main()