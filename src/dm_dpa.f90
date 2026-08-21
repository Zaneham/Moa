! dm_dpa.f90 -- Damage energy to displacements per atom.
! NRT (Norgett 1975) overcounts about threefold; arc-dpa (Nordlund 2018)
! applies the recombination efficiency. b and c are per-material fits.

module dm_dpa
  use iso_c_binding, only: c_double, c_int
  implicit none
  private
  public :: dm_nrt, dm_arc, dm_nrt1, dm_arc1, dm_nrtv, dm_arcv

contains

! ---- Displacement functions ----

! tdam and ed in eV.
elemental function dm_nrt(tdam, ed) result(nu)
  real(c_double), intent(in) :: tdam, ed
  real(c_double)             :: nu

  if (tdam < ed) then
     nu = 0.0_c_double
  else if (tdam < 2.5_c_double*ed) then
     nu = 1.0_c_double
  else
     nu = 0.4_c_double*tdam/ed          ! 0.8*tdam / (2*ed)
  end if
end function dm_nrt

! xi is 1 at the NRT onset and falls away above it.
elemental function dm_arc(tdam, ed, b, c) result(nu)
  real(c_double), intent(in) :: tdam, ed, b, c
  real(c_double)             :: nu, xi, tc

  nu = dm_nrt(tdam, ed)
  tc = 2.5_c_double*ed
  if (tdam >= tc) then
     xi = (1.0_c_double - c)*(tdam/tc)**b + c
     nu = nu*xi
  end if
end function dm_arc

! ---- C entry points ----

function dm_nrt1(tdam, ed) result(nu) bind(C, name="dm_nrt1")
  real(c_double), value :: tdam, ed
  real(c_double)        :: nu

  nu = dm_nrt(tdam, ed)
end function dm_nrt1

function dm_arc1(tdam, ed, b, c) result(nu) bind(C, name="dm_arc1")
  real(c_double), value :: tdam, ed, b, c
  real(c_double)        :: nu

  nu = dm_arc(tdam, ed, b, c)
end function dm_arc1


subroutine dm_nrtv(tdam, ed, nu, n) bind(C, name="dm_nrtv")
  integer(c_int), value      :: n
  real(c_double), value      :: ed
  real(c_double), intent(in) :: tdam(n)
  real(c_double), intent(out):: nu(n)

  nu = dm_nrt(tdam, ed)
end subroutine dm_nrtv

subroutine dm_arcv(tdam, ed, b, c, nu, n) bind(C, name="dm_arcv")
  integer(c_int), value      :: n
  real(c_double), value      :: ed, b, c
  real(c_double), intent(in) :: tdam(n)
  real(c_double), intent(out):: nu(n)

  nu = dm_arc(tdam, ed, b, c)
end subroutine dm_arcv

end module dm_dpa
