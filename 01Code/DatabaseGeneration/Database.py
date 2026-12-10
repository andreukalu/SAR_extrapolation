import pandas as pd
import xarray as xr
import matplotlib
import matplotlib.pyplot as plt
import os
import glob
import datetime
import re
import numpy as np
import traceback
from scipy.signal import find_peaks
from scipy import ndimage as ndi
from matplotlib.patches import Ellipse
from scipy.optimize import minimize

class Database:

    def __init__(self,db_path,sar_postprocessed_path='',sar_statistics_path='',fino_src_path='',images_path=''):

        # Add paths to processed SAR files and FINO1
        self.sar_postprocessed_path = sar_postprocessed_path
        self.sar_statistics_path = sar_statistics_path
        self.fino_src_path = fino_src_path
        
        # Add path to the database file
        self.db_path = db_path

        # Create DB directory
        dirname, fname = os.path.split(db_path)
        if not os.path.isdir(dirname):
            os.makedirs(dirname)

        # Add path to the images folder
        self.images_path = images_path
        
        # Create images directory
        dirname, fname = os.path.split(images_path)
        if not os.path.isdir(dirname):
            os.makedirs(dirname)

    def save_db_to_pickle(self):
        """
        Function to save the database dataframe as a pickle in self.db_path
        """
        self.db.to_pickle(self.db_path)

    def load_db(self):
        """
        Function to load the database dataframe as a class attribute
        """
        self.db = pd.read_pickle(self.db_path)

    def merge_datasets(self,statistics=True,directional_spectrum=True):
        """
        Function that creates the database dataframe by merging the FINO1 database with the SAR products Id and statistics

        Params:
            statistics : Bool
                Indicates if the PSD statistics of the SAR product are computed and are to be added to the database
        """
        # Load FINO1 dataset
        self.fino1_df = pd.read_pickle(self.fino_src_path)

        # Get paths of SAR files
        SAR_files = glob.glob(os.path.join(self.sar_postprocessed_path,'*.nc'))
        
        # Instantiate database dataframe
        db = pd.DataFrame()
        for file in SAR_files:
            
            # Extract the measurement time
            match = re.search(r"\d{8}T\d{6}", file)
            dt_str = match.group(0)
            date_time = datetime.datetime.strptime(dt_str,"%Y%m%dT%H%M%S")

            # Get the closest FINO1 measurement time
            row = self.get_closest_measurement(date_time)

            # Extract the filename and add it to the dataframe
            filename = os.path.basename(file)
            row['filename'] = filename

            # If statistics are to be added, add them to the database dataframe
            if statistics == True:
                try:
                    # Load the SAR statistics file
                    stats_file = os.path.join(self.sar_statistics_path,filename.split('.')[0]+'_statistics.nc')
                    self.stats = xr.open_dataset(stats_file)

                    # Max PSD value if normalized
                    row['psd_max'] = self.stats['psd_max'].values
                    row['power'] = self.stats['power'].values

                    # PSD and phase coherence binning statistics
                    # 1. PSD binned statistics
                    row['max_component'] = [self.stats['max_component'].values]
                    row['min_component'] = [self.stats['min_component'].values]
                    row['mean_component'] = [self.stats['mean_component'].values]
                    row['max_component_coherence'] = [self.stats['max_component_coherence'].values]

                    # 2. Anisotropy
                    row['anisotropy'] = [self.stats['anisotropy'].values]

                    # 3. Phase coherence
                    row['phase_coherence_max'] = [self.stats['phase_coherence_max'].values]
                    row['max_phase_coherence'] = [self.stats['max_phase_coherence'].values]
                    row['min_phase_coherence'] = [self.stats['min_phase_coherence'].values]
                    row['mean_phase_coherence'] = [self.stats['mean_phase_coherence'].values]

                    # 4. Significance
                    row['max_significance'] = [self.stats['max_significance'].values]
                    row['mean_significance'] = [self.stats['mean_significance'].values]
                    row['min_significance'] = [self.stats['min_significance'].values]

                    # 5. Frequency and theta bins used
                    row['f_bins'] = [np.squeeze(np.sort(self.stats['f_bins'].values))]
                    row['theta_bins'] = [np.squeeze(np.sort(self.stats['theta_bins'].values))]

                    # PSD fitting statistics
                    row['A'] = self.stats['A'].values
                    row['an1'] = self.stats['an1'].values
                    row['an2'] = self.stats['an2'].values
                    row['an3'] = self.stats['an3'].values
                    row['an4'] = self.stats['an4'].values
                    row['f01'] = self.stats['f01'].values
                    row['f02'] = self.stats['f02'].values
                    row['f03'] = self.stats['f03'].values
                    row['f04'] = self.stats['f04'].values
                    row['C'] = self.stats['C'].values
                    row['results_dict'] = self.stats['results_dict'].values
                    row['fit_rmse'] = self.stats['fit_rmse'].values
                    
                    if directional_spectrum == True:
                        
                        # Directional spectrum statistics
                        row['S_f'] = [self.stats.S_f.values]
                        row['model_psd'] = [self.stats.model_psd.values]
                        row['freqs'] = [self.stats.R.values[0,:]]
                        row['m0'] = self.stats['m0'].values
                        row['m1'] = self.stats['m1'].values
                        row['m2'] = self.stats['m2'].values
                        row['m3'] = self.stats['m3'].values
                        row['m4'] = self.stats['m4'].values
                        row['theta_m'] = [self.stats.theta_m.values]
                        row['spread'] = [self.stats.spread.values]
                        row['S_f_max'] = [self.stats.S_f_max.values]

                except Exception as e:
                    print(f'Could not add statistics')
                    print(f'Error: {type(e).__name__}: {e}')
                    traceback.print_exc()
            db = pd.concat([db,row])


        db = db.reset_index(drop=True)

        # Add created db to the database
        self.db = db

        try:
            # Identify the atmospheric structures in the database
            self.db = self.structure_identification()
        except Exception as e:
            print(f'Error occurred while identifying atmospheric structures: {type(e).__name__}: {e}')
            traceback.print_exc()

        # Save the database into a pickle
        self.save_db_to_pickle()

        print(f'Database has been generated at {self.db_path}',flush=True)
        return db
         
    def get_closest_measurement(self, date_time, datetime_col='TIME'):
            """
            Finds the row in FINO1 dataframe self.df where datetime_col is closest to target_time_str.
            Requires that the FINO1 dataframe is read with self.read_fino_file()
    
            Params:
            date_time: Datetime.datetime
                Datetime to find in FINO1 dataset
            datetime_col : String
                Name of the datetime column in FINO1 dataset
            
            Returns:
            self.tile : xr.Dataset
                The cropped SAR tile with the added FINO1 information corresponding to the SAR measurement time.
            """
            target_time_str = date_time

            # Parse target string into a pandas Timestamp
            target_dt = pd.to_datetime(target_time_str)
            
            # Ensure the dataframe column is datetime type
            dt_series = pd.to_datetime(self.fino1_df[datetime_col])
            
            # Find index of minimum absolute time difference
            closest_idx = (dt_series - target_dt).abs().idxmin()
            
            # Return the row as a DataFrame (or Series via df.loc[closest_idx])
            row = self.fino1_df.loc[[closest_idx]]
        
            return row

    def load_sar_product(self, idx):
        """
            Loads the pickle corresponding to the idx row of the database
        Params:
        idx : int
            Index of the SAR product of the database to be loaded
        """

        # Get the file path corresponding to the target record
        filename = self.db.iloc[idx]['filename']
        
        path = os.path.join(self.sar_postprocessed_path,filename)
        
        # Load the product
        tile = xr.open_dataset(path)
        self.tile = tile

        self.sar_product = filename
        self.sar_product_meteo = self.db.iloc[idx]

        return tile
    
    ######### PLOT FUNCTIONS #########
    def generate_db_images(self,images_path=''):
        """
        Generates images for the whole database with scene images and FFT images

        Params:
        images_path = String
            Path to where the images will be stored
        """

        if images_path != '':
            self.images_path = images_path

        for index in self.db.index:
            print(f'Generating image {index}')
            try:
                self.load_sar_product(index)
                self.plot_scene(save_image=True,images_path=self.images_path)
                self.plot_fft(save_image=True,images_path=self.images_path)
                self.plot_fft(zoom=True,save_image=True,images_path=self.images_path)
                self.plot_autocorr(save_image=True,images_path=self.images_path)
                self.plot_autocorr(zoom=True,save_image=True,images_path=self.images_path)
            except:
                print('Some printing failed')
            print(f'Image saved at {self.images_path}')

    def generate_db_images_spectral_analysis(self,product_index,f_lim = 1e-2,images_path=''):
        """
        Generates images for the product with product_index and saves them into images_path

        Params:
        images_path = String
            Path to where the images will be stored
        """
        if images_path != '':
            self.images_path = images_path
        else:
            images_path=self.images_path
        
        print(f'Generating image {product_index}')

        try:
            # Load the product_index SAR product
            self.load_sar_product(product_index)

            # Get the SAR product filename
            fname = self.sar_product.split('.')[0]

            # Get the variables values for the plots
            psd = self.tile.psd.values
            ncrs = self.tile['Sigma0_VV_no_targets'].values
            lat = self.tile.lat.values
            lon = self.tile.lon.values
            S_f = self.tile.S_f.values
            model_psd = self.tile.model_psd.values
            S_f_max = self.tile.S_f_max.values
            D_f = self.tile.D_f.values
            theta_m = self.tile.theta_m.values
            spread = self.tile.spread.values
            theta = self.tile.T.values
            freqs = self.tile.R.values
            f_x = self.tile.freq_x.values
            f_y = self.tile.freq_y.values
            phase_coherence = self.tile.phase_coherence.values
            detrended_psd = self.tile.detrended_psd.values
            max_component_2d = self.tile.max_component.values
            min_component_2d = self.tile.min_component.values
            mean_component_2d = self.tile.mean_component.values
            max_component_coherence_2d = self.tile.max_component_coherence.values
            anisotropy = self.tile.anisotropy.values
            phase_coherence_max_2d = self.tile.phase_coherence_max.values
            max_phase_coherence_2d = self.tile.max_phase_coherence.values
            min_phase_coherence_2d = self.tile.min_phase_coherence.values
            mean_phase_coherence_2d = self.tile.mean_phase_coherence.values
            max_significance_2d = self.tile.max_significance.values
            mean_significance_2d = self.tile.mean_significance.values
            min_significance_2d = self.tile.min_significance.values
            
            f_bins = self.tile.f_bins.values
            theta_bins = self.tile.theta_bins.values

            # Convert PSD from dB to linear
            psd = 10.0 ** (psd / 10.0)
            detrended_psd = 10.0 ** (detrended_psd / 10.0)

            # Drop the last frequency bin
            f_bins = f_bins[:-1]

            # Build masks for |f| < f_lim
            idx_x = np.abs(f_x) < f_lim
            idx_y = np.abs(f_y) < f_lim

            # Subset (numpy uses [row, col] = [y, x])
            psd = psd[np.ix_(idx_y, idx_x)]
            # detrended_psd = detrended_psd[np.ix_(idx_y, idx_x)]
            phase_coherence = phase_coherence[np.ix_(idx_y, idx_x)]
            f_x_sub = f_x[idx_x]
            f_y_sub = f_y[idx_y]

            # Compute the radial frequency statistics for the PSD, coherence, and significance
            global_mean_component = 10*np.log10(np.nanmean(10**(mean_component_2d/10), axis=1, keepdims=True))
            global_mean_coherence = np.nanmean(mean_phase_coherence_2d, axis=1, keepdims=True)
            global_mean_significance = np.nanmean(mean_significance_2d, axis=1, keepdims=True)

            # Build figure (30 x 20 cm)
            cm_to_in = 1 / 2.54
            fig = plt.figure(figsize=(30 * cm_to_in, 20 * cm_to_in), constrained_layout=True)

            # Subplot 1: PSD
            ax1 = fig.add_subplot(2, 3, 1)
            ax1.ticklabel_format(axis='both', style='sci', scilimits=(-3, -3), useMathText=True)
            psd_db = 10 * np.log10(psd)
            mesh1 = ax1.pcolormesh(f_x_sub, f_y_sub, psd_db, shading='auto')
            ax1.set_xlabel('f_y [1/m]')
            ax1.set_ylabel('f_x [1/m]')
            ax1.set_xlim([-1e-3, 1e-3])
            ax1.set_ylim([-1e-3, 1e-3])
            ax1.set_title(fname, fontsize=8)
            fig.colorbar(mesh1, ax=ax1)

            sig_2d = (max_component_coherence_2d[:-1,:]-global_mean_component[:-1,:])*max_phase_coherence_2d[:-1,:]
            sig_2d = (max_significance_2d[:-1,:]-global_mean_significance[:-1,:])
            
            sig_2d_trim = sig_2d                       # (n_f, n_θ)
            sig_full = np.concatenate([sig_2d_trim, sig_2d_trim], axis=1)   # (n_f, 2 n_θ)

            theta_full = np.concatenate(
                [theta_bins, theta_bins[1:] + np.pi]
            ) 

            # Subplot 2: Spectrum as a function of f
            ax2 = fig.add_subplot(2, 3, 2)
            ax2.plot(freqs[0,:],10*np.log10(S_f))
            ax2.plot(freqs[0,:],10*np.log10(S_f_max+S_f))
            ax2.plot(freqs[0,:],model_psd)

            # ax2.set_xlim([1e-5,2e-3])
            ax2.set_title('PSD as function of f', pad=20)
            ax2.set_xlabel("f ['1/m']")
            ax2.set_ylabel("S(f) [dB]")
            ax2.set_xscale('log')

            # Subplot 3: Detrended PSD
            ax5 = fig.add_subplot(2, 3, 3, projection='polar')
            mesh = ax5.pcolormesh(
                theta,          # angular edges (radians)
                freqs,              # radial edges
                D_f/np.max(D_f)*2,          # (n_theta, n_f)
                shading='auto',
                cmap='viridis',
                vmin=0,   # or whatever your lower bound is
                vmax=5,
            )
            ax5.set_theta_zero_location('E')   # 0 rad to the right (= +freq_x)
            ax5.set_theta_direction(1)         # counter-clockwise
            ax5.set_rscale('log')
            ax5.set_rlabel_position(270)       # radial labels position
            ax5.set_title('Directional spectrum', pad=20)
            ax5.set_rlim([freqs[0,2],2e-3])
            mesh.set_clim([0,1])
            fig.colorbar(mesh, ax=ax5, label='D_f')
            # ax3 = fig.add_subplot(2, 3, 3)
            # ax3.ticklabel_format(axis='both', style='sci', scilimits=(-3, -3), useMathText=True)
            # mesh3 = ax3.pcolormesh(f_x_sub, f_y_sub, 10*np.log10(detrended_psd), shading='auto')
            # ax3.set_xlabel('f_y [1/m]')
            # ax3.set_ylabel('f_x [1/m]')
            # ax3.set_xlim([-1e-3, 1e-3])
            # ax3.set_ylim([-1e-3, 1e-3])
            # ax3.set_title(fname, fontsize=8)
            # mesh3.set_clim([0,10])
            # fig.colorbar(mesh1, ax=ax3)

            ax4 = fig.add_subplot(2, 3, 4)
            # Render spatial tile using longitude/latitude coordinates
            mesh4 = ax4.pcolormesh(lon, lat, ncrs/np.nanpercentile(ncrs,90), shading='auto', vmin=0, vmax=1)
            ax4.set_xlabel('Lon [deg]')
            ax4.set_ylabel('Lat [deg]')
            fig.colorbar(mesh4, ax=ax4)
    
            # Overlay Bulk Richardson Number (bRi) if available in tile metadata
            ax4.text(
                0.05,
                0.92,
                f"bRi: {self.sar_product_meteo['Ri']:.3f}",
                transform=ax4.transAxes,
                color="white",
                bbox=dict(facecolor="black", alpha=0.6),
            )
    
            # Overlay Wind Shear Exponent (alpha) if available (r"" used for LaTeX \alpha)
            ax4.text(0.05,
                0.82,
                rf"$\alpha$: {self.sar_product_meteo['wind_shear_exponent']:.3f}",
                transform=ax4.transAxes,
                color="white",
                bbox=dict(facecolor="black", alpha=0.6),
            )
    
            # Overlay Obukhov Length (L) if available in tile metadata
            ax4.text(
                0.05,
                0.72,
                f"L: {self.sar_product_meteo['L']:.3f}",
                transform=ax4.transAxes,
                color="white",
                bbox=dict(facecolor="black", alpha=0.6),
            )
          
            # Subplot 5: Mean PSD - f_binned mean PSD
            sig_2d = (mean_component_2d[:-1,:]-global_mean_component[:-1,:])
            sig_2d_trim = sig_2d                       # (n_f, n_θ)
            sig_full = np.concatenate([sig_2d_trim, sig_2d_trim], axis=1)   # (n_f, 2 n_θ)

            
            # Subplot 2: Spectrum as a function of f
            ax2 = fig.add_subplot(2, 3, 5)
            ax2.plot(freqs[0,:],np.unwrap(theta_m,period=180))

            ax2.set_xlim([0,2e-3])
            ax2.set_title('PSD as function of f', pad=20)
            ax2.set_xlabel("f ['1/m']")
            ax2.set_ylabel("theta [deg]")
            ax2.set_ylim([0,180])

            # ax5 = fig.add_subplot(2, 3, 5, projection='polar')
            # wavelength = 1.0 / f_bins
            # mesh = ax5.pcolormesh(
            #     theta_full,          # angular edges (radians)
            #     wavelength,              # radial edges
            #     sig_full,          # (n_theta, n_f)
            #     shading='auto',
            #     cmap='viridis',
            #     vmin=0,   # or whatever your lower bound is
            #     vmax=5,
            # )

            # ax5.set_theta_zero_location('E')   # 0 rad to the right (= +freq_x)
            # ax5.set_theta_direction(1)         # counter-clockwise
            # ax5.set_rscale('log')
            # ax5.set_rlabel_position(270)       # radial labels position
            # ax5.set_title('Component with max coherence v2', pad=20)
            # fig.colorbar(mesh, ax=ax5, label='phase_coherence')
           
            # Subplot 6: Phase coherence
            
            ax2 = fig.add_subplot(2, 3, 6)
            ax2.plot(freqs[0,2:],spread[2:])

            ax2.set_xlim([0,2e-3])
            ax2.set_title('Angular spread', pad=20)
            ax2.set_xlabel("f ['1/m']")
            ax2.set_ylabel("Spread [-]")
            ax2.set_ylim([0,5])

            # sig_2d = (mean_phase_coherence_2d[:-1,:]-global_mean_coherence[:-1,:])
            # sig_2d_trim = sig_2d                       # (n_f, n_θ)
            # sig_full = np.concatenate([sig_2d_trim, sig_2d_trim], axis=1)   # (n_f, 2 n_θ)

            # ax6 = fig.add_subplot(2, 3, 6, projection='polar')
            # wavelength = 1.0 / f_bins
            # mesh = ax6.pcolormesh(
            #     theta_full,          # angular edges (radians)
            #     wavelength,              # radial edges
            #     sig_full,          # (n_theta, n_f)
            #     shading='auto',
            #     cmap='viridis',
            #     vmin=0,   # or whatever your lower bound is
            #     vmax=0.5,
            # )

            # ax6.set_theta_zero_location('E')   # 0 rad to the right (= +freq_x)
            # ax6.set_theta_direction(1)         # counter-clockwise
            # ax6.set_rscale('log')
            # ax6.set_rlabel_position(270)       # radial labels position
            # ax6.set_title('Component with max coherence v2', pad=20)
            # fig.colorbar(mesh, ax=ax6, label='phase_coherence')

            # Save the figure
            base = fname[:-3] if fname.endswith('.nc') else fname
            out_path = os.path.join(images_path, f'{base}_analysis.png')
            fig.savefig(out_path, dpi=300, bbox_inches='tight')

            plt.close(fig)
            print(f'Image saved at {out_path}',flush=True)

        except Exception as e:
            print(f'Could not process file')
            print(f'Error: {type(e).__name__}: {e}')
            traceback.print_exc()

    def generate_db_images_for_single_product(self,product_index,images_path='',scene=True,fft=True,AC=True):
            """
            Generates images for the whole database with scene images and FFT images
    
            Params:
            images_path = String
                Path to where the images will be stored
            """
    
            if images_path != '':
                self.images_path = images_path
    
            print(f'Generating image {product_index}')
            try:
                self.load_sar_product(product_index)
                if scene == True:
                    self.plot_scene(save_image=True,images_path=self.images_path)

                if fft == True:
                    self.plot_fft(save_image=True,images_path=self.images_path)
                    self.plot_fft(zoom=True,save_image=True,images_path=self.images_path)

                if AC == True:
                    self.plot_autocorr(save_image=True,images_path=self.images_path)
                    self.plot_autocorr(zoom=True,save_image=True,images_path=self.images_path)
            except:
                print('Some printing failed')
            print(f'Image saved at {self.images_path}',flush=True)

    def plot_scene(self, var_name="Sigma0_VV_no_targets", clim_low=0, clim_high=0.1, normalize = True, save_image=False, images_path=''):
        """Plots a spatial map of a specified target variable from the SAR tile
        using latitude and longitude coordinates.

        Params:
        var_name : str, optional
            The variable inside self.tile to display (default:
            'Sigma0_VV_no_targets').
        clim_low : float, optional
            Minimum colorbar display threshold (default: 0).
        clim_high : float, optional
            Maximum colorbar display threshold (default: 0.1).
        """
        fig = plt.figure()
        
        # Render spatial tile using longitude/latitude coordinates
        if normalize == True:
            plot = (self.tile[var_name]/np.nanmax(self.tile[var_name])).plot(x="lon", y="lat")
        else:
            plot = self.tile[var_name].plot(x="lon", y="lat")

        # Set dynamic range / color intensity limits for backscatter values
        plot.set_clim(clim_low, clim_high)

        # Get current plot axes handle for adding annotation overlays
        ax = fig.gca()

        # Overlay Bulk Richardson Number (bRi) if available in tile metadata
        ax.text(
            0.05,
            0.92,
            f"bRi: {self.sar_product_meteo['Ri']:.3f}",
            transform=ax.transAxes,
            color="white",
            bbox=dict(facecolor="black", alpha=0.6),
        )

        # Overlay Wind Shear Exponent (alpha) if available (r"" used for LaTeX \alpha)
        ax.text(0.05,
            0.82,
            rf"$\alpha$: {self.sar_product_meteo['wind_shear_exponent']:.3f}",
            transform=ax.transAxes,
            color="white",
            bbox=dict(facecolor="black", alpha=0.6),
        )

        # Overlay Obukhov Length (L) if available in tile metadata
        ax.text(
            0.05,
            0.72,
            f"L: {self.sar_product_meteo['L']:.3f}",
            transform=ax.transAxes,
            color="white",
            bbox=dict(facecolor="black", alpha=0.6),
        )
        
        plt.title(self.sar_product)

        if save_image == True:
            img_path = os.path.join(images_path,self.sar_product.split('.')[0])
            plt.savefig(img_path, dpi=150, bbox_inches="tight")
            plt.close(fig)
        else:
            plt.show()
        

    def plot_fft(self, clim_low=-40, clim_high=0, zoom=False, save_image=False, images_path=''):
        """Plots the 2D Power Spectral Density (PSD) calculated from the SAR imagery
        and overlays corresponding atmospheric stability metrics (Ri, alpha, L).

        Params:
        clim_low : float, optional
            Lower limit for the spectral power intensity scale in dB (default: 30).
        clim_high : float, optional
            Upper limit for the spectral power intensity scale in dB (default: 50).
        zoom : bool, optional
            If True, zooms in on low spatial frequency components near the spectral
            center.
            If False, plots the full PSD spectrum (default: False).
        """
        fig = plt.figure()

        # Slice spatial frequencies if zoom mode is enabled
        if not zoom:
            plot = self.tile.psd.plot()
        else:
            # Crop frequency axes around central low-frequency domain
            plot = self.tile.psd.sel(
                freq_x=slice(-0.005, 0.005), freq_y=slice(-0.005, 0.005)
            ).plot()

        # Apply colormap and set power intensity bounds
        plot.set_cmap("viridis")
        plot.set_clim(clim_low, clim_high)

        plt.title(self.sar_product)

        # Get current plot axes handle for adding annotation overlays
        ax = plt.gca()

        # Overlay Bulk Richardson Number (bRi) if available in tile metadata
        if "Ri" in self.tile:
            ax.text(
                0.05,
                0.92,
                f"bRi: {self.tile.Ri.item():.3f}",
                transform=ax.transAxes,
                color="white",
                bbox=dict(facecolor="black", alpha=0.6),
            )

        # Get current plot axes handle for adding annotation overlays
        ax = fig.gca()

        # Overlay Bulk Richardson Number (bRi) if available in tile metadata
        ax.text(
            0.05,
            0.92,
            f"bRi: {self.sar_product_meteo['Ri']:.3f}",
            transform=ax.transAxes,
            color="white",
            bbox=dict(facecolor="black", alpha=0.6),
        )

        # Overlay Wind Shear Exponent (alpha) if available (r"" used for LaTeX \alpha)
        ax.text(0.05,
            0.82,
            rf"$\alpha$: {self.sar_product_meteo['wind_shear_exponent']:.3f}",
            transform=ax.transAxes,
            color="white",
            bbox=dict(facecolor="black", alpha=0.6),
        )

        # Overlay Obukhov Length (L) if available in tile metadata
        ax.text(
            0.05,
            0.72,
            f"L: {self.sar_product_meteo['L']:.3f}",
            transform=ax.transAxes,
            color="white",
            bbox=dict(facecolor="black", alpha=0.6),
        )
        
        plt.title(self.sar_product)

        if save_image == True:
            if zoom == False:
                img_path = os.path.join(images_path,self.sar_product.split('.')[0]+'_FFT')
                plt.savefig(img_path, dpi=150, bbox_inches="tight")
            else:
                img_path = os.path.join(images_path,self.sar_product.split('.')[0]+'_FFT_zoom')
                plt.savefig(img_path, dpi=150, bbox_inches="tight")
            plt.close(fig)
        else:
            plt.show()

    def plot_autocorr(self, clim_low=0, clim_high=0.1, zoom=False, save_image=False, images_path=''):
        """Plots the 2D Power Spectral Density (PSD) calculated from the SAR imagery
        and overlays corresponding atmospheric stability metrics (Ri, alpha, L).

        Params:
        clim_low : float, optional
            Lower limit for the spectral power intensity scale in dB (default: 30).
        clim_high : float, optional
            Upper limit for the spectral power intensity scale in dB (default: 50).
        zoom : bool, optional
            If True, zooms in on low spatial frequency components near the spectral
            center.
            If False, plots the full PSD spectrum (default: False).
        """
        fig = plt.figure()

        # Slice spatial frequencies if zoom mode is enabled
        if not zoom:
            plot = self.tile.autocorr.plot()
        else:
            # Crop frequency axes around central low-frequency domain
            plot = self.tile.autocorr.sel(
                lag_x=slice(-10e3, 10e3), lag_y=slice(-10e3, 10e3)
            ).plot()

        # Apply colormap and set power intensity bounds
        plot.set_cmap("viridis")
        plot.set_clim(clim_low, clim_high)

        plt.title(self.sar_product)

        # Get current plot axes handle for adding annotation overlays
        ax = plt.gca()

        # Overlay Bulk Richardson Number (bRi) if available in tile metadata
        if "Ri" in self.tile:
            ax.text(
                0.05,
                0.92,
                f"bRi: {self.tile.Ri.item():.3f}",
                transform=ax.transAxes,
                color="white",
                bbox=dict(facecolor="black", alpha=0.6),
            )

        # Get current plot axes handle for adding annotation overlays
        ax = fig.gca()

        # Overlay Bulk Richardson Number (bRi) if available in tile metadata
        ax.text(
            0.05,
            0.92,
            f"bRi: {self.sar_product_meteo['Ri']:.3f}",
            transform=ax.transAxes,
            color="white",
            bbox=dict(facecolor="black", alpha=0.6),
        )

        # Overlay Wind Shear Exponent (alpha) if available (r"" used for LaTeX \alpha)
        ax.text(0.05,
            0.82,
            rf"$\alpha$: {self.sar_product_meteo['wind_shear_exponent']:.3f}",
            transform=ax.transAxes,
            color="white",
            bbox=dict(facecolor="black", alpha=0.6),
        )

        # Overlay Obukhov Length (L) if available in tile metadata
        ax.text(
            0.05,
            0.72,
            f"L: {self.sar_product_meteo['L']:.3f}",
            transform=ax.transAxes,
            color="white",
            bbox=dict(facecolor="black", alpha=0.6),
        )
        
        plt.title(self.sar_product)

        if save_image == True:
            if zoom == False:
                img_path = os.path.join(images_path,self.sar_product.split('.')[0]+'_AC')
                plt.savefig(img_path, dpi=150, bbox_inches="tight")
            else:
                img_path = os.path.join(images_path,self.sar_product.split('.')[0]+'_AC_zoom')
                plt.savefig(img_path, dpi=150, bbox_inches="tight")
            plt.close(fig)
        else:
            plt.show()
        
    def plot_wind_shear_profile(self):
        # Plot the wind shear fit for the first wind profile
        plt.figure()
        # Plot the actual wind profile
        wind_speed_columns = [col for col in self.sar_product_meteo.columns if col.startswith('WSPD') and 'CUP' in col and "MAX" not in col and "MIN" not in col and "MC" in col and "VAR" not in col]
        altitudes = [int(col.split('_')[-1][:-1]) for col in wind_speed_columns]  # Extract altitudes from column names

        wind_speeds = self.sar_product_meteo[wind_speed_columns].values  # Extract wind speed values 

        idx = 5
        # Sort altitudes and corresponding wind speeds
        sorted_indices = np.argsort(altitudes)
        altitudes = np.array(altitudes)[sorted_indices]
        wind_speeds = wind_speeds[:, sorted_indices]
        plt.plot(wind_speeds[idx,:], altitudes)

        # Plot the fitted wind shear line
        z1 = altitudes[0]
        z2 = altitudes[-1]
        WSPD_z1 = wind_speeds[0]
        WSPD_z2 = wind_speeds[-1]
        alpha = self.sar_product_meteo['wind_shear_exponent'].iloc[idx]

        fitted_profile = WSPD_z1*(altitudes/z1)**alpha
        plt.plot(fitted_profile,altitudes)   

######################################################################
################## OLD FUNCTIONS #####################################
######################################################################

    def structure_identification_old(self, num_structures = 20, wl_lo = 500, wl_hi = 10000, psd_th = -20, coh_th=0, sig_th=3):
        df = self.db

        if 'components' not in df.columns:
            df['components'] = None
        
        df['components'] = df['components'].astype(object)
        for idx, row in df.iterrows():
            f_bins = row['f_bins']
            theta_bins = row['theta_bins']
            wavelengths = 1/f_bins[:-1]
            theta_bins = theta_bins[:-1]

            mean_significance_2d = row['mean_significance']
            max_significance_2d = row['max_significance']
            
            global_mean_significance = np.nanmean(mean_significance_2d, axis=1, keepdims=True)
            significance_2d = (max_significance_2d-global_mean_significance)
            max_component_coherence = row['max_component_coherence']
            max_component = row['max_component']
            mean_component = row['mean_component']
            global_mean_amplitude = np.nanmean(mean_component, axis=1, keepdims=True)
            # significance_2d = (max_component-global_mean_amplitude)
            mean_coherence = row['mean_phase_coherence']

            theta_2d, wavelengths_2d = np.meshgrid(theta_bins,wavelengths)
            mask = (wavelengths_2d>=wl_lo) & (wavelengths_2d <= wl_hi) & (mean_component>psd_th) & (mean_coherence>coh_th)

            max_component_coherence = max_component_coherence[mask]
            max_component = max_component[mask]
            
            significance = significance_2d[mask]

            internal_wavelengths = wavelengths_2d[mask]
            internal_theta = theta_2d[mask]
            components_magnitudes = mean_component[mask]
            component_coherence = mean_coherence[mask]

            most_significant_components = []
            most_significant_idx = np.argsort(significance, axis=None)[::-1]

            n = 0
            for component_idx in most_significant_idx:
                internal_component_significance = significance.ravel()[component_idx]
                internal_component_magnitude = components_magnitudes.ravel()[component_idx]
                internal_component_coherence = component_coherence.ravel()[component_idx]
                internal_wavelength = internal_wavelengths.ravel()[component_idx]
                theta = np.degrees(internal_theta.ravel()[component_idx])
                if np.isnan(significance.ravel()[component_idx]):
                    continue

                if significance.ravel()[component_idx]<sig_th:
                    break

                component_dict = {'significance':internal_component_significance,
                                'magnitude': internal_component_magnitude,
                                'coherence': internal_component_coherence,
                                'wavelength': internal_wavelength,
                                'theta': theta}
                most_significant_components.append(component_dict)
                n += 1
                if n >= num_structures - 1:
                    break
                    
            df.at[idx, 'components'] = most_significant_components
        print(f_bins)
        return df
    
    def half_width_1d(self, y, i, units, baseline=None):
        p = y[i]
        base = baseline if baseline is not None else y.min()
        half = (p) - 3
        li = i
        while li > 0 and y[li - 1] > half:
            li -= 1
        ri = i
        while ri < len(y) - 1 and y[ri + 1] > half:
            ri += 1
        distance = units[ri] - units[li] + 1
        offset = (units[ri] + units[li])/2 - units[i]
        return distance, offset
    
    def gaussian_2d(self, coords, A, mx, my, sx, sy, B):
        x, y = coords
        return B + A * np.exp(
            -((x - mx)**2) / (2 * sx**2)
            -((y - my)**2) / (2 * sy**2)
        )

    def fit_peak_mle(self, Z, cx, cy, half_window=15):
        """Fit a 2D Gaussian to a local window around (cx, cy)."""
        # 1. Extract window
        y0, y1 = max(0, cy - half_window), min(Z.shape[0], cy + half_window + 1)
        x0, x1 = max(0, cx - half_window), min(Z.shape[1], cx + half_window + 1)
        window = Z[y0:y1, x0:x1].astype(float)

        window = window - np.nanmin(window)

        yy, xx = np.mgrid[y0:y1, x0:x1]
        coords = (xx.ravel(), yy.ravel())
        z = window.ravel()

        # 2. Initial guess
        A0 = window.max() - np.median(window)
        B0 = np.median(window)
        sx0 = sy0 = half_window / 3
        p0 = [A0, cx, cy, sx0, sy0, B0]

        # 3. Bounds (prevent runaway sigma)
        bounds = [
            (0, None),                    # A >= 0
            (x0, x1), (y0, y1),           # centroid within window
            (0.5, half_window),           # sigma_x
            (0.5, half_window),           # sigma_y
            (None, None),                 # background
        ]

        # 4. Negative log-likelihood (Gaussian noise)
        def neg_log_likelihood(params):
            A, mx, my, sx, sy, B = params
            model = self.gaussian_2d(coords, A, mx, my, sx, sy, B)
            resid = z - model
            sigma_n = max(np.std(resid), 1e-6)
            return 0.5 * np.sum((resid / sigma_n)**2) + len(z) * np.log(sigma_n)

        result = minimize(neg_log_likelihood, p0, bounds=bounds, method="L-BFGS-B")

        A, mx, my, sx, sy, B = result.x

        return {
            "centroid": (mx, my),
            "sigma": (abs(sx), abs(sy)),
            "amplitude": A,
            "background": B,
            "success": result.success,
        }

    def find_peaks_2d_prominence(self,Z,wavelength,theta,prominence=3.0,smooth_sigma=1.0,min_distance=1,pad_width=5,pad_mode="edge"):# 'edge', 'reflect', 'wrap', 'constant'
        # Z = [wavelength x theta]
        Zf = Z.astype(float)
        
        if smooth_sigma > 0:
            Zf = ndi.gaussian_filter(Zf, smooth_sigma)

        height, width = Zf.shape
        theta_og = theta
        Zf = np.concat([Zf,Zf],axis=1)
        theta = np.unwrap(np.concat([theta,theta]))
        # Pad to give every cell a full neighbourhood
        Zp = np.pad(Zf, pad_width, mode=pad_mode)

        Hp, Wp = Zp.shape
        mask = np.ones((Hp, Wp), dtype=bool)

        # Row-wise peaks
        row_peaks = np.zeros((Hp, Wp), dtype=bool)
        for i in range(Hp):
            idx, _ = find_peaks(Zp[i, :],
                                prominence=prominence,
                                distance=min_distance)
            row_peaks[i, idx] = True

        # Column-wise peaks
        col_peaks = np.zeros((Hp, Wp), dtype=bool)
        for j in range(Wp):
            idx, _ = find_peaks(Zp[:, j],
                                prominence=prominence,
                                distance=min_distance)
            col_peaks[idx, j] = True

        struct = np.ones((3, 3), dtype=bool)          # 8-connected neighbourhood

        row_peaks_d = ndi.binary_dilation(row_peaks, structure=struct)
        col_peaks_d = ndi.binary_dilation(col_peaks, structure=struct)

        mask = row_peaks_d & col_peaks_d

        # Crop back to original size
        mask = mask[pad_width:-pad_width, pad_width:-pad_width]

        # Merge adjacent True pixels into centroids
        lab, n = ndi.label(mask, structure=np.ones((3, 3), dtype=int))
        peaks = []
        for k in range(1, n + 1):
            wavelength_s, theta_s = np.where(lab == k)
            imax = np.argmax(Zf[wavelength_s, theta_s])
            max_wavelength = wavelength_s[imax]
            max_theta = theta_s[imax]
            fit_params = self.fit_peak_mle(Zf, max_theta, max_wavelength, half_window=5)
            wavelength_centroid = fit_params['centroid'][1]
            theta_centroid = fit_params['centroid'][0] % (width - 1)

            # Get the ellipses idxs
            wavelength_idx_i = np.max([int(wavelength_centroid - fit_params['sigma'][1]/2),0])
            wavelength_idx_f = np.min([int(wavelength_centroid + fit_params['sigma'][1]/2),height - 1])
            theta_idx_i = np.max([int(theta_centroid - fit_params['sigma'][0]/2),0])
            theta_idx_f = np.min([int(theta_centroid + fit_params['sigma'][0]/2),width - 1])

            wavelength_width = wavelength[wavelength_idx_f]-wavelength[wavelength_idx_i]
            theta_width = theta_og[theta_idx_f] - theta_og[theta_idx_i] 
            wavelength_offset = (wavelength[wavelength_idx_f] + wavelength[wavelength_idx_i])/2
            theta_offset = (theta_og[theta_idx_f] + theta_og[theta_idx_i])/2
            amplitude = fit_params['amplitude']
            max_theta = max_theta % width
            peaks.append((max_wavelength, max_theta, Zf[int(round(max_wavelength)), int(round(max_theta))], wavelength_centroid, theta_centroid, amplitude, wavelength_width, theta_width, wavelength_offset, theta_offset))

        return peaks, mask

    def structure_identification(self):

        df = self.db
        if 'components' not in df.columns:
            df['components'] = None

        df['components'] = df['components'].astype(object)
        for idx, row in df.iterrows():
            f_bins = row['f_bins']
            theta_bins = row['theta_bins']

            wavelengths = 1/f_bins[:-1]
            theta_bins = theta_bins[:-1]

            max_component_coherence = row['max_component_coherence']
            max_component = row['max_component']
            mean_component = row['mean_component']
            max_coherence = row['max_phase_coherence']
            global_mean_component = np.nanmean(mean_component, axis=1, keepdims=True)
            significance_2d = (mean_component-global_mean_component)

            mean_significance_2d = row['mean_significance']
            max_significance_2d = row['max_significance']
            
            global_mean_significance = np.nanmean(mean_significance_2d, axis=1, keepdims=True)
            significance_2d = (max_significance_2d-global_mean_significance)
            significance_2d = significance_2d[:-1,:-1]

            peaks, mask = self.find_peaks_2d_prominence(
                        10**(significance_2d/10),
                        wavelengths,
                        theta_bins,
                        prominence=3.0,          # in dB (or in whatever unit Z is)
                        smooth_sigma=0.0,        # e.g. 1.0 to denoise first
                        min_distance=1,          # in pixels, per direction
                        pad_mode='wrap' # OG edge
                    )
            
            peaks_list = []
            
            for peak in peaks:

                p_theta = int(peak[1])
                p_wavelength = int(peak[0])
                centroid_wavelength = int(peak[3])
                centroid_theta = int(peak[4])
                v = peak[5]
                wavelength_width = peak[6]
                theta_width = peak[7]
                wavelength_offset = peak[8]
                theta_offset = peak[9]
                
                if v < 3:
                    continue
                component_dict = {'significance':v,
                                'wavelength':wavelengths[centroid_wavelength],
                                'theta':np.rad2deg(theta_bins[centroid_theta]),
                                'coherence':max_coherence[centroid_wavelength,centroid_theta],
                                'mean_magnitude':mean_component[centroid_wavelength,centroid_theta],
                                'max_magnitude':max_component[centroid_wavelength,centroid_theta],
                                'wavelength_width':wavelength_width,
                                'theta_width':theta_width,
                                'wavelength_offset':wavelength_offset,
                                'theta_offset':theta_offset,
                                'amplitude': v
                                }
                peaks_list.append(component_dict)
                
            df.at[idx, 'components'] = peaks_list
        return df

    def generate_db_images_structure_analysis(self, idx, images_path=''):

        if images_path != '':
            self.images_path = images_path
        else:
            images_path=self.images_path

        row = self.db.loc[[idx]]
        flat = pd.json_normalize(
            row.to_dict("records"),
            record_path="components",
            meta="filename"   # keep whatever parent id you have; drop if none
        )
        
        df = flat.copy()
        df["short"] = df["filename"]

        # Fix color scales across all files so panels are comparable
        sig_lo, sig_hi = [0,20] #df["significance"].quantile([0.05, 0.95])
        mag_lo, mag_hi = [-20,0] #df["magnitude"].quantile([0.05, 0.95])
        wl_lo,  wl_hi  = [200,10000] #df["wavelength"].quantile([0.0, 1.0])
        coh_lo, coh_hi = [0,1.0] #df["coherence"].quantile([0.05, 0.95])

        fname = df["short"].iloc[0]
        fig = plt.figure(figsize=(12, 9))
        fig.suptitle(fname, fontsize=13, y=0.98)

        # ── 1) Polar: wavelength vs theta, color = magnitude ─────────────
        ax1 = fig.add_subplot(2, 2, 1, projection="polar")
        sc = ax1.scatter(
            np.deg2rad(df["theta"]), df["wavelength"],
            c=df["coherence"], cmap="coolwarm",
            vmin=coh_lo, vmax=coh_hi,
            s=df["significance"]*8, edgecolor="k", linewidth=0.5
        )

        for _, peak in df.iterrows():
            N = 400                                  # number of vertices — you choose
            t = np.linspace(0, 2 * np.pi, N)

            theta_c = np.deg2rad(peak["theta"]) + np.deg2rad(peak['theta_offset'])
            r_c     = peak["wavelength"] + np.deg2rad(peak['wavelength_offset'])
            a_theta = peak["theta_width"]      / 2   # half-width in radians (or θ units)
            a_r     = peak["wavelength_width"] / 2   # half-height in r units

            theta = theta_c + a_theta * np.cos(t)
            r     = r_c     + a_r     * np.sin(t)

            ax1.plot(theta, r, color="red", linewidth=2)
        ax1.set_theta_zero_location("E")
        ax1.set_theta_direction(1)
        ax1.set_rlim(wl_lo,wl_hi)
        ax1.set_rscale('log')
        ax1.set_rticks([500, 1000, 2000, 5000])
        ax1.set_title("wavelength vs theta\n(color=coherence, size=significance)", fontsize=10)
        plt.colorbar(sc, ax=ax1, shrink=0.75, pad=0.1)

        # ── 2) significance vs coherence, color = wavelength ─────────────
        ax2 = fig.add_subplot(2, 2, 2)
        sc = ax2.scatter(
            df["significance"], df["coherence"],
            c=df["wavelength"], cmap="viridis",
            vmin=wl_lo, vmax=wl_hi,
            s=80, edgecolor="k"
        )
        ax2.set_xlabel("significance")
        ax2.set_ylabel("coherence")
        ax2.set_xlim(sig_lo,sig_hi)
        ax2.set_ylim(coh_lo,coh_hi)
        ax2.set_title("significance vs coherence\n(color=wavelength)", fontsize=10)
        ax2.grid('on')
        plt.colorbar(sc, ax=ax2, shrink=0.85)

        # ── 3) magnitude vs wavelength, color = theta ────────────────────
        ax3 = fig.add_subplot(2, 2, 3)
        sc = ax3.scatter(
            df["wavelength"], df["mean_magnitude"],
            c=df["theta"], cmap="twilight",
            s=80, edgecolor="k"
        )
        ax3.set_xlabel("wavelength")
        ax3.set_ylabel("magnitude")
        ax3.set_title("magnitude vs wavelength\n(color=theta)", fontsize=10)
        ax3.set_ylim(mag_lo,mag_hi)
        ax3.set_xlim(wl_lo,wl_hi)
        ax3.grid('on')
        plt.colorbar(sc, ax=ax3, shrink=0.85, label="theta (°)")

        # ── 4) Bar chart: significance per structure, labeled by theta ───
        ax4 = fig.add_subplot(2, 2, 4)
        order = df.sort_values("theta").reset_index(drop=True)
        labels = [f"{t:.0f}°" for t in order["theta"]]
        bars = ax4.bar(range(len(order)), order["significance"],
                    color=plt.cm.viridis(
                        (order["coherence"] - coh_lo) / (coh_hi - coh_lo + 1e-9)
                    ),
                    edgecolor="k")
        ax4.set_xticks(range(len(order)))
        ax4.set_xticklabels(labels, rotation=45)
        ax4.set_xlabel("theta (°)")
        ax4.set_ylabel("significance")
        ax4.set_ylim(0,sig_hi)
        ax4.set_title("significance per structure\n(bar color = coherence)", fontsize=10)

        plt.tight_layout(rect=[0, 0, 1, 0.96])
        
        base = fname[:-3] if fname.endswith('.nc') else fname
        out_path = os.path.join(images_path, f'{base}_structure_analysis.png')
        fig.savefig(out_path, dpi=300, bbox_inches='tight')
        plt.close(fig)