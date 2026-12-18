import h5py
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from mpl_toolkits.axes_grid1.axes_divider import make_axes_locatable
from matplotlib import ticker

def load_hdf5_data(file_path):
    """
    Load data from a HDF5 file

    Parameters
    ----------
    file_path : string
        Path to the hdf5 file

    Returns
    -------
    data_frame : dict
        A dictionary containing the data.

    """

    # load HDF5 data
    h5f = h5py.File(file_path, 'r')
    data_frame = {}

    # convert HDF5 data to a dictionary
    for key in h5f.keys():
        print('Loaded %s' % key)
        data_frame[key] = h5f[key][()]

    return data_frame

def load_dns(file_path):
    """
    Load (DNS) velocity data from file_path:

        ./data/ubar_Re_nel_N.hdf5,

    where Re, nel, N are the Reynolds number, number of elements,
    and the number of time stamps. Data is stored in self.data.

    Parameters
    ----------
    file_path : string
        The file name.

    Returns
    -------
    None.

    """
    data = {}
    with h5py.File(file_path, 'r') as h5f:
        tmp = {}
        for key, item in h5f['ubar'].items():
            tmp[int(key)] = item[:]
        data['ubar'] = tmp

    n_steps = max(list(data['ubar'].keys()))
    print('Loaded %s ubar profiles from %s.' % (n_steps, file_path))
    return data

def get_ubar(u, nel, p):
    """
    Extract the large-scale velocity u_bar from u.

    Parameters
    ----------
    u : array
        A high-res velocity profile.
    nel : integer
        The number of elements in the LSE solver.
    p : integer
        The number of fine-scale points in a large-scale element.

    Returns
    -------
    u_bar : array
        The large-scale velocity.

    """
    
    u_bar = np.zeros([nel + 1])

    for e in range(nel):

        # start and end index of nodal values
        start_idx = e * (p - 1)
        end_idx = (e + 1) * (p - 1) + 1
        u_bar[e] = u[start_idx]

    u_bar[e + 1] = u[end_idx-1]

    return u_bar

def get_u_per_element(u, nel, p):

    u_dns = {}

    for e in range(nel):

        # start and end index of nodal values
        start_idx = e * (p - 1)
        end_idx = (e + 1) * (p - 1) + 1

        # DNS velocity in element e
        u_dns[e] = u[start_idx:end_idx].flatten()

    return u_dns

def plot_Ge(Ge, h, **kwargs):
    """
    Plot the element Green's function.

    Parameters
    ----------
    Ge : array, shape (p, p) or list of arrays
        The element Green's function.

    Returns
    -------
    fig : pyplot figure
        The figure handle.

    """
    
    if type(Ge) is np.ndarray:
        Ge = [Ge]

    # fine-scale local mesh
    xx = np.linspace(0, h, Ge[0].shape[0])
    xx1, xx2 = np.meshgrid(xx, xx)
    xx1 = xx1.T
    xx2 = xx2.T
    
    N = len(Ge)
    fig = plt.figure()

    plot_type = kwargs.get('plot_type', ['3D' for n in range(N)])

    for n in range(N):
        if plot_type[n] == '3D':
            ax = fig.add_subplot(1, N, n + 1, projection='3d')
            ax.plot_surface(xx1, xx2, Ge[n], cmap=cm.coolwarm, linewidth=0)
            ax.view_init(elev=35, azim=10)
            ax.set_xticks([])
            ax.set_yticks([])
            ticks = ax.get_zticks()
            ax.set_zticks([0, ticks[-1]])
            ax.set_zlim([0, ticks[-1]])
            ax.set_xlabel('x', fontsize=10, labelpad=-10)
            ax.set_ylabel('y', fontsize=10, labelpad=-10)

            # Get rid of colored axes planes
            # First remove fill
            ax.xaxis.pane.fill = False
            ax.yaxis.pane.fill = False
            ax.zaxis.pane.fill = False

            # Now set color to white
            ax.xaxis.pane.set_edgecolor('w')
            ax.yaxis.pane.set_edgecolor('w')
            ax.zaxis.pane.set_edgecolor('w')
            # To get rid of the grid as well:
            ax.grid(False)
        
        elif plot_type[n] == '2D':
            ax = fig.add_subplot(1, N, n + 1)
            im = ax.contourf(Ge[n], 100, cmap=cm.coolwarm)#, vmin=-0.8, vmax = 0.8)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.axis('scaled')
            ax.set_title('difference')
            # create an axes on the right side of ax. The width of cax will be 5%
            # of ax and the padding between cax and ax will be fixed at 0.05 inch.
            divider = make_axes_locatable(ax)
            cax = divider.append_axes("right", size="5%", pad=0.05)
            cb = plt.colorbar(im, cax=cax)
            # tick formatting to scientific notation
            cb.ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.1e'))
            ticks = cb.ax.get_yticks()
            cb.ax.set_yticks([ticks[0], 0, ticks[-1]])           

    plt.tight_layout()

    return fig