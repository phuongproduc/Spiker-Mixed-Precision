import subprocess as sp
import numpy as np
from random import randint


def createDir(dirName):

	"""
	Create a new directory. If it already exists it is firstly remove.

	INPUT:

		dirName: string. Name of the directory to create
	"""

	# Check if the directory exists
	cmdString = "if [[ -d " + dirName + " ]]; then "

	# If it exists remove it
	cmdString += "rm -r " + dirName + "; "
	cmdString += "fi; "

	# Create the directory
	cmdString += "mkdir " + dirName + "; "
	
	# Run the complete bash command
	sp.run(cmdString, shell=True, executable="/bin/bash")


def ceil_pow2(x):

	power = 0
	go = True

	while go:
		if x // 2**power == 0 or x // 2**power == 1 and \
			x % 2**power == 0:

			go = False

		else:
			power += 1
			
	return 2**power

def n_bytes(x):

	if x == 0:
		return 1

	return int((x-1) // 8) + 1


def floor_pow2(x):

	power = 0
	go = True

	while go:
		if x // 2**power == 1 or x == 0:
			go = False

		else:
			power += 1
			
	return 2**power


def random_binary(min_value = 0, max_value = 255, bitwidth = 8):

	if max_value > 2**bitwidth - 1 or min_value < 0:
		raise ValueError("Random number not representable on "
				"bitwidth\n")

	rand_int = randint(min_value, max_value)

	return "{0:{fill}{width}{base}}".format(rand_int, fill = 0,
		width = bitwidth, base = "b")

def int_to_bin(value, width = 8, fill = 0):

	if value < 0:
		value = 2**width + value

	return "{0:{fill}{width}{base}}".format(value, fill = fill, width =
			width, base = "b")

def int_to_hex(value, width = 8, fill = 0):

	if value < 0:
		value = 16**width + value

	return "{0:{fill}{width}{base}}".format(value, fill = fill, width =
			width, base = "x")


def fixed_point_array(numpyArray, bitwidth, fixed_point_decimals=0, conv_type="unsigned"):
    """
    Convert a NumPy array into fixed-point integer representation.
    Scaled, rounded, saturated, returned as int64 array.

    Parameters
    ----------
    numpyArray : ndarray (float)
    bitwidth : int
    fixed_point_decimals : int (fp_dec)
    conv_type : str, "signed" or "unsigned"

    Returns
    -------
    ndarray (int64) of quantized integer values
    """
    scaled = np.round(numpyArray * (2 ** fixed_point_decimals))
    fp_array = scaled.astype(np.int64)

    if conv_type == "signed":
        hi = 2**(bitwidth - 1) - 1
        lo = -2**(bitwidth - 1)
    else:  # unsigned
        hi = 2**bitwidth - 1
        lo = 0

    fp_array = np.clip(fp_array, lo, hi)
    return fp_array.astype(np.int64)


def obj_types(obj):
    """Return the class names for an object and its inheritance chain."""
    if obj is None:
        return []

    return [cls.__name__ for cls in type(obj).__mro__]


def is_iterable(obj):
	try:
		iter(obj)
		return True
	except TypeError:
		return False


def generate_spikes(filename, n_spikes, n_cycles):

	with open(filename, "w") as fp:
		for i in range(n_cycles):
			if i > 2**n_spikes-1:
				i = 2**n_spikes-1
			fp.write(int_to_bin(i, n_spikes) + "\n")
