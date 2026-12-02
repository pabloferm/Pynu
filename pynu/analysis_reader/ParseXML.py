import xml.etree.ElementTree as ET
import sys
import collections
import numpy as np
import itertools


class ParseXML:
    """Class handling the xml input analysis file, reading all the items for the analysis and
    storing them to be used elsewhere.
    """

    def __init__(self, xmlfile='AnalysisFiles/test.xml', check=False) -> None:
        """Initiates class with input analysis file, declares the necessary lists and dicts.

        Args:
            xmlfile (str): Name of the xml analysis input file.
            check (bool): Optional. Checks consistency of the analysis.
        """

        self.check = check
        self.tree = ET.parse(xmlfile)  # create element tree object
        self.root = self.tree.getroot()  # get root element of XML file

        """Profiling or marginalization, important to know how to treat analysis parameters:
        - Profiling: there are physics parameters which form a grid to sample and systematics 
        which are minimize over for each grid point.
        - Marginalization: No grids, no difference between physics and nuisance in the analysis.
        Fixed parameters are treated equally.
        """
        # Maybe we don't need the previous, it can be handled when calling the fitter.
        self.profiling = False
        self.wSyst = False
        # Read description of the analysis method from the XML file
        self.analysis_method()

        if self.profiling:
            print("We're profiling")
        else:
            print("We're marginalizing")

        # Declare lists and dicts for Physics parameters
        self.PhysicsList = []
        self.Physics = {}
        self.PhysTrue = {}
        self.PhysTrueList = []

        self.PhysPoints = {}
        self.PhysPointsList = []
        self.PhysEdges = {}

        # INCLUDE PRIORS TO PHYSICS PARAMETERS
        self.PhysNominal = {}
        self.PhysNominalList = []
        self.PhysSigma = {}
        self.PhysSigmaList = []
        self.PhysDistribution = {}
        self.PhysDistributionList = []

        # Declare lists and dicts for Fixed parameters
        self.FixedList = []
        self.Fixed = {}
        self.FixedValue = {}
        self.FixedValueList = []

        # Declare lists and dicts for Nuisance parameters
        self.NuisanceList = []
        self.Nuisance = {}
        self.NuisNominal = {}
        self.NuisNominalList = []
        self.NuisSigma = {}
        self.NuisSigmaList = []
        self.NuisDistribution = {}
        self.NuisDistributionList = []
        self.NuisEdges = {}
        # Optional fields, only used if a nuisance parameter needs to be reclassified
        # as physics (flat distribution, profiling — see _reclassify_flat_nuisance).
        self.NuisTrue = {}
        self.NuisPoints = {}

       # Declare lists and dicts for Experiments details and files
        self.MCFiles = {}
        self.MCyears = {}
        self.DataFiles = {}
        self.Exposure = {}
        self.Experiments = {}
        self.ExpTarget = {}

        # Whether this is a data fit (some DataFiles configured) or a sensitivity /
        # Asimov analysis (no DataFiles anywhere). Set for real in read_experiments();
        # defaults to False (sensitivity) until then.
        self.is_data_fit = False


        if self.profiling:
            # If profiling, build the physics grid
            self.PhysGrid = {}
            self.PhysGridList = []

            # Check if we want the spherical grid
            self.n_sphere = False
            self.n_sphere_cut = None

    @staticmethod
    def _cast(value: str):
        """Convert an XML text value to int/float where possible, else leave as string."""
        value = (value or "").strip()
        try:
            return int(value)
        except ValueError:
            pass
        try:
            return float(value)
        except ValueError:
            pass
        return value

    def _get_key(self, parent, tag):
        """Safely read and cast a child tag's text. Returns None if the tag is missing."""
        elem = parent.find(tag)
        return self._cast(elem.text) if elem is not None else None

    def _status(self, elem) -> bool:
        """Safely read a <status> child tag and interpret it as a bool. Missing status
        (or missing/unparseable value) is treated as inactive (False) rather than crashing.
        """
        value = self._get_key(elem, 'status')
        if value is None:
            return False
        try:
            return bool(int(value))
        except (TypeError, ValueError):
            return False

    def _resolve_edges(self, min_val, max_val, sigma_val, nominal_val, pname, sname):
        """Resolves the [min, max] edges for a physics or nuisance parameter.

        Both physics and nuisance parameters need edges: physics for building the
        profiling grid, and both physics and nuisance for marginalization (where
        they're treated equally). If explicit min/max values are given in the XML,
        those are used as-is. Otherwise, the parameter must have both a sigma and a
        nominal value defined, and the edges are computed as
        [nominal - 3*sigma, nominal + 3*sigma]. If neither is available, the analysis
        cannot proceed.

        Args:
            min_val: explicit min value from the XML (or None).
            max_val: explicit max value from the XML (or None).
            sigma_val: sigma value from the XML (or None).
            nominal_val: nominal value from the XML (or None).
            pname (str): parameter name, used only for the error message.
            sname (str): source name, used only for the error message.

        Returns:
            list: [lo, hi] edges.
        """
        if min_val is not None and max_val is not None:
            return [min_val, max_val]
        if sigma_val is not None and nominal_val is not None:
            return [nominal_val - 3 * sigma_val, nominal_val + 3 * sigma_val]
        sys.exit(
            f"Parameter '{pname}' in source '{sname}' has no min/max defined in the "
            f"XML file, and cannot fall back to nominal +/- 3*sigma because sigma "
            f"and/or nominal are also missing. Please define either min and max, or "
            f"both sigma and nominal, for this parameter.")

    @staticmethod
    def _is_flat(distribution) -> bool:
        """Whether a distribution value denotes a flat (uninformative) prior."""
        return isinstance(distribution, str) and distribution.strip().lower() == 'flat'

    def _require_reference_or_edges(self, min_val, max_val, nominal_val, true_val, pname, sname):
        """A parameter must have some notion of a reference value — either a nominal
        or a true value — OR explicit min/max edges. If it has neither a nominal nor
        a true value, min and max must both be explicitly defined (there's nothing
        to fall back on).

        Args:
            min_val, max_val: explicit edges from the XML (or None).
            nominal_val, true_val: nominal/true values from the XML (or None).
            pname (str): parameter name, for the error message.
            sname (str): source name, for the error message.

        Returns:
            None. Exits with an error if the condition is violated.
        """
        if nominal_val is None and true_val is None and (min_val is None or max_val is None):
            sys.exit(
                f"Parameter '{pname}' in source '{sname}' has neither a nominal nor "
                f"a true value, so min and max must both be explicitly defined.")

    def analysis_method(self) -> None:
        """Reads the statistical method to be used in the analysis. Expects exactly one
        active <Method> block in the XML file; exits with an error if zero or more than
        one are found.
        """
        active_methods = []
        for method_elem in self.root.findall('.//Method'):
            if self._status(method_elem):
                active_methods.append(method_elem)

        if len(active_methods) == 0:
            sys.exit('No active Method found in the XML file. ')
        if len(active_methods) > 1:
            sys.exit('More than one active sMethods found in the XML file. ')

        method_elem = active_methods[0]
        name = method_elem.attrib.get('name')

        sampler = None
        minimizer = None
        params = {}

        for child in method_elem:
            if child.tag == 'sampler':
                sampler = child.attrib.get('name')
            elif child.tag == 'minimizer':
                minimizer = child.attrib.get('name')
            else:
                params[child.tag] = self._cast(child.text)

        if sampler is None:  # Profiling
            self.method = {
                'name': name,
                'minimizer': minimizer,
                'params': params,
            }
            self.profiling = True
        elif minimizer is None:  # Marginalization
            self.method = {
                'name': name,
                'sampler': sampler,
                'params': params,
            }
        else:
            sys.exit('No minimizer or sampler has been defined.')

        print('------------------------------------')
        print('Analysis method:')
        print(' + ', self.method)
        print('====================================')

    def set_spherical_grid(self, radius=1) -> None:
        """Calls the n-dimensional sphere cut over the analysis grid of points.

        Args:
            float (optional): relative radius of the elipse in each dimension

        Returns:
            None
        """
        self.n_sphere = True
        self.n_sphere_cut = self.apply_n_sphere(radius=radius)
        print(f"****************************************************************")
        print(
            f"**** Your analysis grid has gone from {self.NumberOfPhysPoints} to {np.sum(self.n_sphere_cut)} points. ****")
        print(f"****************************************************************")

    def do_point(self, point) -> bool:
        """Checks whether a point has to be analized or not.

        Args:
            int: index of point in the analysis

        Returns:
            bool
        """
        if self.n_sphere and self.n_sphere_cut is not None:
            return self.n_sphere_cut[point]
        return True

    def get_analysis(self) -> None:
        """ Sets structure and analysis variables from XML file depending on
        the type of method, profiling or marginalization.

        Args:
            None

        Returns:
            None
        """

        if self.profiling:
            self.get_profiling_analysis()
        else:
            self.get_marginalization_analysis()

    def get_marginalization_analysis(self) -> None:
        """

        Args:
            None

        Returns:
            None
        """
        self.read_sources()
        self.read_detectors()
        self.read_experiments()
        self.read_oscillations()

        # Remove remmanents from profiling grid. NOTE: PhysEdges is deliberately NOT
        # deleted here (unlike PhysPoints/PhysPointsList) — for marginalization, physics
        # and nuisance parameters are treated equally, and both need edges (min/max),
        # which are merged below rather than discarded.
        del self.PhysPoints
        del self.PhysPointsList

        # Merge Nuisance into Physics to ensure equal treatment in the analysis (marginalization)
        self.PhysicsList = []
        self.PhysTrueList = []
        self.PhysNominalList = []
        self.PhysSigmaList = []
        self.PhysDistributionList = []

        for key in self.Physics.keys():
            self.Physics[key] += self.Nuisance[key]
            self.PhysTrue[key].update(self.NuisNominal[key])
            self.PhysNominal[key].update(self.NuisNominal[key])
            self.PhysSigma[key].update(self.NuisSigma[key])
            self.PhysDistribution[key].update(self.NuisDistribution[key])
            # Edges are parallel lists (one entry per parameter name, in the same
            # order as Physics[key]/Nuisance[key]), so concatenating them the same
            # way as Physics[key] += Nuisance[key] keeps everything aligned.
            self.PhysEdges[key] += self.NuisEdges[key]

            self.PhysicsList += self.Physics[key]
            self.PhysTrueList += self.PhysTrue[key].values()
            self.PhysNominalList += self.PhysNominal[key].values()
            self.PhysSigmaList += self.PhysSigma[key].values()
            self.PhysDistributionList += self.PhysDistribution[key].values()

        # Remove nuisances to avoid double counting
        del self.Nuisance
        del self.NuisanceList
        del self.NuisNominal
        del self.NuisNominalList
        del self.NuisSigma
        del self.NuisSigmaList
        del self.NuisDistribution
        del self.NuisDistributionList
        del self.NuisEdges
        del self.NuisTrue
        del self.NuisPoints

        # Post-merge safeguards, now that Physics holds the full merged set:
        self.fill_missing_distribution()   # missing distribution -> assumed flat
        self.validate_merged_sigma()       # non-flat parameters need a sigma
        self.warn_true_nominal_mismatch()  # non-fatal notice only
        self.validate_true_values()        # same sensitivity/data-fit rule as profiling

        print(self.PhysTrueList)

    def get_profiling_analysis(self) -> None:
        """Sets all analysis variables, that is all the sources, targets, detectors and oscillation
        parameters of the given analysis. It also computes the number of nuisance and physics parameters,
        in case it is useful at some point.
        Further, if the option 'check' is `True`, it performs consistency checks to the analysis file.

        Args:
            None

        Returns:
            None
        """
        self.read_sources()
        self.read_detectors()
        self.read_experiments()
        self.read_oscillations()
        # self.read_method_parameters()

        # Flat-distribution nuisance parameters become physics (grid) parameters,
        # and true values are required unless this is a data fit — both must happen
        # before the grid is built.
        self.reclassify_flat_nuisance()
        self.validate_true_values()

        # dict of arrays with all physics points for each parameter
        self.PhysGrid = self.physics_grid()
        # cartesian product of the previous arrays
        self.FullPhysicsGrid = self.cartesian_physics_grid()
        self.n_sphere = True

        self.wSyst = self.with_nuisance()  # True if analysis with nuisance

        # number of physics parameters.
        self.NumberOfPhys = len(self.PhysicsList)
        # number of physics points.
        self.NumberOfPhysPoints = np.prod(self.PhysPointsList)
        # number of nuisance parameters.
        self.NumberOfNuis = len(self.NuisanceList)

        # Optional checks
        if self.check:
            self.check_nuisance()
            self.check_physics()
            self.check_fixed()
            self.check_sources()

        del self.root

    def apply_n_sphere(self, radius=1) -> np.dtype[np.bool]:
        """Removes the corners of the n-dimensional grid of physics point to be probed,
        accepting only those points inside a n-dimensional elipse.
        This is useful to reduce the number of points to be evaluated during grid search
        as the expected best fit values are suposed to be towards the center of the grid.
        NOTICE: Please use it wisely.

        Args:
            float (optional): relative radius of the elipse in each dimension

        Returns:
            Numpy array of bools
        """
        if "Ordering" in self.PhysicsList:
            _means = np.zeros(self.NumberOfPhys - 1)
            _radii = np.zeros(self.NumberOfPhys - 1)
        else:
            _means = np.zeros(self.NumberOfPhys)
            _radii = np.zeros(self.NumberOfPhys)
        kk = 0
        for par in self.Physics:
            for j, item in enumerate(self.Physics[par]):
                print(par, item)
                if item == 'Ordering':
                    pass
                else:
                    _means[kk] = 0.5 * (self.PhysEdges[par]
                                        [j][0] + self.PhysEdges[par][j][-1])
                    _radii[kk] = - _means[kk] + self.PhysEdges[par][j][-1]
                    kk += 1
        norm_grid = (self.FullPhysicsGrid - _means) / _radii
        return np.sum(norm_grid**2, axis=1) <= radius

    def with_nuisance(self):
        """Checks if the analysis contains nuisance parameters or it's stats. only.

        Args:
            None

        Returns:
            Bool
        """
        if self.NuisanceList:
            return True
        return False

    def read_sources(self):
        """Reads the neutrino source to be included in the analysis

        Args:
            None

        Returns:
            Bool
        """
        self.sources = self.reader('NeutrinoSource')
        print('------------------------------------')
        print('Neutrino sources considered:')
        for s in self.sources:
            print(' + ', s)
        print('====================================')

    def read_detectors(self):
        """Reads the neutrino targets from each detector to be included in the analysis

        Args:
            None

        Returns:
            Bool
        """
        self.targets = self.reader('NeutrinoTarget')
        print('------------------------------------')
        print('Neutrino targets considered:')
        for s in self.targets:
            print(' + ', s)
        print('====================================')

    def read_experiments(self):
        """Reads the neutrino experiments to be included in the analysis associating detectors
        with neutrino sources.

        Args:
            None

        Returns:
            Bool
        """
        self.detectors = self.reader('NeutrinoExperiment')
        print('------------------------------------')
        print('Detectors considered:')
        for s in self.detectors:
            print(' + ', s)
        print('====================================')
        # print(f' + {self.Nuisance}')

        self.is_data_fit = any(
            info.get('DataFiles')
            for sources in self.Experiments.values()
            for info in sources.values())
        
    def read_oscillations(self):
        """Reads the neutrino oscillation scenario and parameters of the analysis.

        Args:
            None

        Returns:
            Bool
        """
        self.oscillations = self.reader('NeutrinoOscillations')
        print('------------------------------------')
        print('Oscillation scenario:')
        for i, s in enumerate(self.oscillations):
            if i > 0:
                sys.exit('*********************************************************\n** You have selected multiple oscillation scenarios. ****\n** Please restric to a SINGLE scenario which contains ***\n** all the parameters. **********************************\n*********************************************************')
            print(' + ', s)
        self.SCENARIO = self.oscillations[0]
        print('====================================')

    def check_sources(self):
        """Checks that the neutrino sources declared are the same of the experiments.

        Args:
            None

        Returns:
            None. Raises error if finds a mismatch.
        """
        sources2 = []
        for i in self.Experiments.keys():
            for j in self.Experiments[i].keys():
                sources2.append(j)
        if collections.Counter(self.sources) == collections.Counter(sources2):
            print(
                'You have specified the following files for each experiment and source:')
            for i in self.Experiments.keys():
                for j in self.Experiments[i].keys():
                    print(' - MC files for ' + j + ' in ' + i)
                    print('   + ' + str(self.Experiments[i][j]['MCFiles']))
            for i in self.Experiments.keys():
                for j in self.Experiments[i].keys():
                    print(' - Data files for ' + j + ' in ' + i)
                    print('   + ' + str(self.Experiments[i][j]['DataFiles']))
        else:
            sys.exit(
                'You are missing some files for some sources or experiments. Please, check your xml file.')
        print('====================================')

    def physics_grid(self):
        """Builds the arrays with all the physics points to be sampled from in the analysis.

        Args:
            None

        Returns:
            Dict with the structure {parameter (str): numpy.array}
        """
        phys_grid = {}
        for par in self.Physics:
            phys_grid[par] = {}
            for j, item in enumerate(self.Physics[par]):
                if item == 'Ordering':
                    phys_grid[par][item] = np.array(self.PhysEdges[par][j])
                elif item[-1].isdigit():
                    if int(item[-1]) > 3:
                        phys_grid[par][item] = np.geomspace(
                            self.PhysEdges[par][j][0],
                            self.PhysEdges[par][j][-1],
                            self.PhysPoints[par][j])
                    else:
                        phys_grid[par][item] = np.linspace(
                            self.PhysEdges[par][j][0],
                            self.PhysEdges[par][j][-1],
                            self.PhysPoints[par][j])
                else:
                    phys_grid[par][item] = np.linspace(
                        self.PhysEdges[par][j][0],
                        self.PhysEdges[par][j][-1],
                        self.PhysPoints[par][j])
        return phys_grid

    def cartesian_physics_grid(self):
        """Builds the grid of physics points to be sampled from in the analysis. It is computed as the cartesian
        product of the 'self.PhysGrid' arrays and ordered in the same way.
        the

        Args:
            None

        Returns:
            List of lists with all the pysics points.
        """
        v = []
        for par in self.PhysGrid.keys():
            for item, values in self.PhysGrid[par].items():
                v.append(values)
        return [*itertools.product(*v)]

    def spherical_physics_grid(self):
        pass

    def check_nuisance(self):
        """Prints each nuisance parameter to be checked by user.

        Args:
            None

        Returns:
            None
        """
        if not self.Nuisance:
            print('No nuisance parameters (already merged into Physics, or none declared).')
            print('====================================')
            return
        print('List of Nuisance')
        for source in self.Nuisance:
            print(f' + From {source}: {self.Nuisance[source]}')
        print('====================================')

    def check_physics(self):
        """Prints each physics parameter to be checked by user.

        Args:
            None

        Returns:
            None. Exits if there are no physics parameters.
        """
        print('List of Physics/Fit')
        for source in self.Physics:
            print(f' + From {source}: {self.Physics[source]}')
        if len(self.PhysicsList) == 0:
            sys.exit('I am done, you requested nothing to fit.')
        print('====================================')

    def check_fixed(self):
        """Prints each fixec parameter to be checked by user.

        Args:
            None

        Returns:
            None
        """
        print('List of Fixed')
        for source in self.Fixed:
            print(f' + From {source}: {self.Fixed[source]}')
        print('====================================')

    def validate_true_values(self):
        """A physics parameter's true value is only required for a sensitivity/Asimov
        analysis (no data files configured anywhere) — that's what defines the
        Asimov dataset to generate. For a data fit, true values are not used at all
        and are simply ignored if present.

        This must run after read_experiments() (so self.is_data_fit is known) and,
        for marginalization, after the nuisance-into-physics merge (so reclassified/
        merged parameters are included too).

        Args:
            None

        Returns:
            None. Exits with an error naming the first physics parameter missing a
            true value, if this is a sensitivity analysis.
        """
        if self.is_data_fit:
            return
        for sname, pars in self.PhysTrue.items():
            for s, true_val in pars.items():
                if true_val is None:
                    sys.exit(
                        f"Physics parameter '{s}' in source '{sname}' has no true "
                        f"value defined. A true value is required for sensitivity "
                        f"analyses (no data files configured). If this is meant to "
                        f"be a data fit, configure DataFiles for at least one "
                        f"experiment/source.")

    def reclassify_flat_nuisance(self):
        """For profiling, a nuisance parameter normally gets profiled/minimized over
        using a Gaussian (or other informative) prior. A nuisance parameter with a
        FLAT distribution has no informative prior to profile over in that sense, so
        it's promoted to a physics parameter instead — i.e. added to the sampled
        grid like any other physics parameter.

        Only meaningful for profiling; marginalization merges all nuisance
        parameters into Physics anyway, so there's nothing to reclassify there.

        Requires a <points> value on the nuisance definition once reclassified
        (since it now needs a grid resolution, unlike a normal nuisance parameter).
        If no explicit <true> value was given, the nominal value is used as the
        assumed true value for the (now-physics) parameter.

        Args:
            None

        Returns:
            None. Exits with an error if a flat nuisance parameter has no <points>.
        """
        for sname in list(self.Nuisance.keys()):
            flat_names = [
                s for s in self.Nuisance[sname]
                if self._is_flat(self.NuisDistribution[sname].get(s))]
            for s in flat_names:
                points_val = self.NuisPoints.get(sname, {}).get(s)
                if points_val is None:
                    sys.exit(
                        f"Nuisance parameter '{s}' in source '{sname}' has a flat "
                        f"distribution, so it must be promoted to a physics "
                        f"parameter for profiling, but has no <points> value. "
                        f"Please add one.")
                nominal_val = self.NuisNominal[sname][s]
                true_val = self.NuisTrue.get(sname, {}).get(s)
                if true_val is None:
                    true_val = nominal_val  # nuisance has no separate 'true' concept

                idx = self.Nuisance[sname].index(s)
                edge = self.NuisEdges[sname][idx]

                self.Physics[sname].append(s)
                self.PhysicsList.append(s)
                self.PhysTrue[sname][s] = true_val
                self.PhysTrueList.append(true_val)
                self.PhysNominal[sname][s] = nominal_val
                self.PhysNominalList.append(nominal_val)
                self.PhysSigma[sname][s] = self.NuisSigma[sname].get(s)
                self.PhysSigmaList.append(self.NuisSigma[sname].get(s))
                self.PhysDistribution[sname][s] = 'flat'
                self.PhysDistributionList.append('flat')
                self.PhysPoints[sname].append(points_val)
                self.PhysPointsList.append(points_val)
                self.PhysEdges[sname].append(edge)

                # Remove from the nuisance side so it's not double-counted/minimized.
                self.Nuisance[sname].remove(s)
                self.NuisanceList.remove(s)
                del self.NuisSigma[sname][s]
                del self.NuisNominal[sname][s]
                del self.NuisDistribution[sname][s]
                self.NuisEdges[sname].pop(idx)
                self.NuisTrue.get(sname, {}).pop(s, None)
                self.NuisPoints.get(sname, {}).pop(s, None)

                print(
                    f"Notice: nuisance parameter '{s}' in source '{sname}' has a "
                    f"flat distribution and has been reclassified as a physics "
                    f"parameter.")

        # The flat *List attributes were built by simple appends during parsing and
        # aren't safely index-adjustable after removal above, so rebuild them from
        # the (now-updated) nested dicts to guarantee they stay consistent.
        self.NuisSigmaList = [v for d in self.NuisSigma.values() for v in d.values()]
        self.NuisNominalList = [v for d in self.NuisNominal.values() for v in d.values()]
        self.NuisDistributionList = [
            v for d in self.NuisDistribution.values() for v in d.values()]

    def fill_missing_distribution(self):
        """For marginalization, a (merged) physics parameter with no distribution
        specified is assumed to have a flat (uninformative) prior.

        Args:
            None

        Returns:
            None
        """
        for sname, pars in self.PhysDistribution.items():
            for s in pars:
                if pars[s] is None:
                    pars[s] = 'flat'
        self.PhysDistributionList = [
            v for d in self.PhysDistribution.values() for v in d.values()]

    def validate_merged_sigma(self):
        """After nuisance parameters are merged into Physics for marginalization,
        every (merged) parameter needs a sigma UNLESS its distribution is flat (a
        flat prior has no width). This mirrors the requirement enforced on nuisance
        parameters at parse time, now applied uniformly to the merged set — which
        also includes parameters that were physics all along.

        Args:
            None

        Returns:
            None. Exits with an error naming the first offending parameter.
        """
        for sname, pars in self.PhysDistribution.items():
            for s, dist in pars.items():
                if not self._is_flat(dist) and self.PhysSigma[sname].get(s) is None:
                    sys.exit(
                        f"Parameter '{s}' in source '{sname}' has no sigma and a "
                        f"non-flat distribution ('{dist}'). Provide a sigma, or set "
                        f"its distribution to 'flat'.")

    def warn_true_nominal_mismatch(self):
        """In marginalization there's no conceptual distinction between a
        parameter's true and nominal value — everything is part of the same fit,
        with no separate "grid truth" vs "prior center". A mismatch isn't
        necessarily wrong (e.g. deliberately testing a biased scenario), so this
        warns rather than errors; tighten to a sys.exit here if you'd rather this be
        enforced strictly.

        Args:
            None

        Returns:
            None
        """
        for sname, pars in self.PhysTrue.items():
            for s, true_val in pars.items():
                nominal_val = self.PhysNominal.get(sname, {}).get(s)
                if true_val is not None and nominal_val is not None and true_val != nominal_val:
                    print(
                        f"Notice: parameter '{s}' in source '{sname}' has different "
                        f"true ({true_val}) and nominal ({nominal_val}) values.")

    def get_nominal_values(self, keyw):
        """Returns the merged fixed/nuisance-nominal/physics-true values for a given source.

        Args:
            keyw (str): Name of the source/experiment (a key of FixedValue/NuisNominal/PhysTrue).

        Returns:
            Dict: {parameter_name: value} merged across fixed, nuisance-nominal, and
            physics-true values for that source. Sources missing from any of the three
            dicts simply contribute nothing from that dict (no KeyError).
        """
        values = (
            self.FixedValue.get(keyw, {})
            | self.NuisNominal.get(keyw, {})
            | self.PhysTrue.get(keyw, {})
        )
        return values

    def get_tune(self, tune):
        """Returns the source or Physics Tunes block of a given parameter/tune.

        Args:
            tune (str): Name  of the parameter or tune.

        Returns:
            Str of the block of the given tune.
        """
        for all_parameters in [self.Nuisance, self.Physics, self.Fixed]:
            for source, pars in all_parameters.items():
                if tune in pars:
                    return source

    def reader(self, item, atrib='name'):
        """Main general method for reading a given item or block from the analysis xml file. It adds the
        read information into the class variables classifying each of the tunes as fixed, nuisance or
        physics as stated in the xml file.

        Args:
            item (str): It provides the block to be read. 'NeutrinoSource', 'NeutrinoTarget', etc.
            atrib (str, optional): By default this variable is set to 'name' as it is the most common use
            to read a whole block. However, further functionality is provided to read a given tune or
            parameter in a block.

        Returns:
            None if atrib == 'name' and a list of items in the rest of the cases.
        """
        itemList = []
        for source in self.root.iter(item):
            if atrib == 'name':
                if self._status(source):
                    sname = source.attrib['name']
                    itemList.append(source.attrib[atrib])
                    if item == 'NeutrinoOscillations':
                        self.Flavors = int(self._get_key(source, 'flavors'))
                        print(self.Flavors)
                    elif item == 'NeutrinoExperiment':
                        self.Experiments[sname] = {}
                        self.ExpTarget[sname] = source.find(
                            'target').attrib['name']
                        for src in source.findall('source'):
                            if self._status(src):
                                MCFiles = []
                                DataFiles = []
                                for fi in src.findall('MCFiles'):
                                    if self._status(fi):
                                        MCFiles.append(fi.attrib['name'])
                                for fi in src.findall('DataFiles'):
                                    if self._status(fi):
                                        DataFiles.append(fi.attrib['name'])
                                Exposure = self._get_key(src, 'exposure')
                                MCyears = self._get_key(src, 'MCexposure')
                                self.Experiments[sname][src.attrib['name']] = {
                                    'MCFiles': MCFiles, 'TotalMCexposure': MCyears,
                                    'DataFiles': DataFiles, 'Exposure': Exposure}
                    self.Nuisance[sname] = []
                    self.NuisSigma[sname] = {}
                    self.NuisNominal[sname] = {}
                    self.NuisDistribution[sname] = {}
                    self.NuisEdges[sname] = []
                    self.NuisTrue[sname] = {}
                    self.NuisPoints[sname] = {}
                    for nuis in source.findall('nuisance'):
                        if self._status(nuis):
                            s = nuis.attrib['name']
                            if s == 'Ordering':
                                sys.exit(
                                    'Neutrino mass ordering cannot be a nuisance parameter. Please, test both ordering hypotheses.')
                            else:
                                sigma_val = self._get_key(nuis, 'sigma')
                                nominal_val = self._get_key(nuis, 'nominal')
                                min_val = self._get_key(nuis, 'min')
                                max_val = self._get_key(nuis, 'max')
                                dist_val = self._get_key(nuis, 'distribution')
                                # Optional fields, only used if this nuisance parameter
                                # later needs reclassifying as physics (flat + profiling).
                                true_val = self._get_key(nuis, 'true')
                                points_val = self._get_key(nuis, 'points')

                                # A nuisance parameter must always have a nominal value
                                # (it's the center of its prior / minimization start).
                                if nominal_val is None:
                                    sys.exit(
                                        f"Nuisance parameter '{s}' in source '{sname}' "
                                        f"has no nominal value defined. All nuisance "
                                        f"parameters must have a nominal value.")
                                # A sigma is required unless the prior is flat
                                # (uninformative — nothing to define a width for).
                                if not self._is_flat(dist_val) and sigma_val is None:
                                    sys.exit(
                                        f"Nuisance parameter '{s}' in source '{sname}' "
                                        f"has no sigma and a non-flat distribution "
                                        f"('{dist_val}'). Provide a sigma, or set its "
                                        f"distribution to 'flat'.")

                                self.NuisSigma[sname][s] = sigma_val
                                self.NuisSigmaList.append(sigma_val)
                                self.NuisNominal[sname][s] = nominal_val
                                self.NuisNominalList.append(nominal_val)
                                self.NuisDistribution[sname][s] = dist_val
                                self.NuisDistributionList.append(dist_val)
                                self.NuisTrue[sname][s] = true_val
                                self.NuisPoints[sname][s] = points_val
                                # Nuisance parameters need edges too (used equally with
                                # physics parameters during marginalization): explicit
                                # min/max if given in the XML, else nominal +/- 3*sigma.
                                self.NuisEdges[sname].append(self._resolve_edges(
                                    min_val, max_val, sigma_val, nominal_val, s, sname))
                                self.Nuisance[sname].append(s)
                                self.NuisanceList.append(s)
                    self.Fixed[sname] = []
                    self.FixedValue[sname] = {}
                    for fix in source.findall('fixed'):
                        if self._status(fix):
                            s = fix.attrib['name']
                            if s == 'Ordering':
                                # kept uncast/unstripped intentionally to match the
                                # 'normal'/'inverted' string values used elsewhere
                                self.FixedValue[sname][s] = self._get_key(fix, 'value')
                                self.FixedValueList.append(
                                    self._get_key(fix, 'value'))
                                self.Fixed[sname].append(s)
                                self.FixedList.append(s)
                            else:
                                self.FixedValue[sname][s] = self._get_key(
                                    fix, 'value')
                                self.FixedValueList.append(
                                    self._get_key(fix, 'value'))
                                self.Fixed[sname].append(s)
                                self.FixedList.append(s)
                    self.Physics[sname] = []
                    self.PhysTrue[sname] = {}
                    self.PhysNominal[sname] = {}
                    self.PhysSigma[sname] = {}
                    self.PhysDistribution[sname] = {}
                    self.PhysPoints[sname] = []
                    self.PhysEdges[sname] = []
                    for phys in source.findall('physics'):
                        s = phys.attrib['name']
                        if s == 'Ordering':
                            points = self._get_key(phys, 'points')
                            min_val = self._get_key(phys, 'min')
                            max_val = self._get_key(phys, 'max')
                            no = 1 if (
                                (isinstance(min_val, str) and 'norm' in min_val)
                                or (isinstance(max_val, str) and 'norm' in max_val)
                            ) else 0
                            io = 1 if (
                                (isinstance(min_val, str) and 'inv' in min_val)
                                or (isinstance(max_val, str) and 'inv' in max_val)
                            ) else 0
                            if io + no == 2 and points == 2 or (io + no == 0 or points == 0):  # If no MO is specified, assume both
                                self.PhysTrue[sname][s] = self._get_key(phys, 'true')
                                self.PhysTrueList.append(
                                    self._get_key(phys, 'true'))
                                self.PhysPoints[sname].append(2)
                                self.PhysPointsList.append(2)
                                self.PhysEdges[sname].append(
                                    ['normal', 'inverted'])
                                self.Physics[sname].append(s)
                                self.PhysicsList.append(s)
                            elif io + no == 1 and points == 1:
                                if io:
                                    self.FixedValue[sname][s] = 'inverted'
                                    self.FixedValueList.append('inverted')
                                    self.Fixed[sname].append(s)
                                    self.FixedList.append(s)
                                elif no:
                                    self.FixedValue[sname][s] = 'normal'
                                    self.FixedValueList.append('normal')
                                    self.Fixed[sname].append(s)
                                    self.FixedList.append(s)
                                print(
                                    'Notice: Parameter ' +
                                    str(s) +
                                    ' has been moved to fixed.')
                            else:
                                sys.exit(
                                    'Please, take a look to the Ordering, something is not well defined.')
                        else:
                            min_val = self._get_key(phys, 'min')
                            max_val = self._get_key(phys, 'max')
                            sigma_val = self._get_key(phys, 'sigma')
                            nominal_val = self._get_key(phys, 'nominal')
                            points_val = self._get_key(phys, 'points')
                            # Fixed check must not fire on None == None (both min and max
                            # simply absent, to be resolved via nominal +/- 3*sigma below)
                            # and must not crash comparing points_val when it's None.
                            is_degenerate_range = (
                                min_val is not None and max_val is not None
                                and min_val == max_val)
                            # points <= 1 only makes sense for the profiling grid — a
                            # marginalization parameter has no "points" to collapse.
                            is_single_point = (
                                self.profiling and points_val is not None
                                and points_val <= 1)
                            if is_degenerate_range or is_single_point:
                                # this parameter should be fixed
                                self.FixedValue[sname][s] = self._get_key(phys, 'true')
                                self.FixedValueList.append(
                                    self._get_key(phys, 'true'))
                                self.Fixed[sname].append(s)
                                self.FixedList.append(s)
                                print(
                                    'Notice: Parameter ' +
                                    str(s) +
                                    ' has been moved to fixed.')
                            else:
                                # Physics parameters need edges for the profiling grid,
                                # and (together with nuisance parameters) for
                                # marginalization. Explicit min/max win if given; else
                                # fall back to nominal +/- 3*sigma; else error out.
                                true_val = self._get_key(phys, 'true')
                                self._require_reference_or_edges(
                                    min_val, max_val, nominal_val, true_val, s, sname)
                                edge = self._resolve_edges(
                                    min_val, max_val, sigma_val, nominal_val, s, sname)
                                self.PhysTrue[sname][s] = true_val
                                self.PhysTrueList.append(true_val)
                                self.PhysPoints[sname].append(points_val)
                                self.PhysPointsList.append(points_val)
                                self.PhysEdges[sname].append(edge)
                                self.PhysSigma[sname][s] = sigma_val
                                self.PhysSigmaList.append(sigma_val)
                                self.PhysNominal[sname][s] = nominal_val
                                self.PhysNominalList.append(nominal_val)
                                self.PhysDistribution[sname][s] = self._get_key(
                                    phys, 'distribution')  # .strip()
                                self.PhysDistributionList.append(
                                    self._get_key(phys, 'distribution'))
                                self.Physics[sname].append(s)
                                self.PhysicsList.append(s)
            else:
                itemList.append(source.attrib[atrib])
        return itemList